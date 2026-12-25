#!/usr/bin/env python3
"""Tables and plots of a run -> <ABL_HOME>/report/<run>/ (report.md, results.csv, success_time.png, success_fixes.png).
Training time = agent working time + practice time.   python scripts/report.py --run main"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ABL  # noqa: E402
from plan import folder, load_tasks  # noqa: E402

ARMS = {"lib": "Library", "nolib": "No library"}
KINDS = ("library reading", "research", "thinking and coding", "analysis", "adapter training")


def kind(name: str, inp: dict) -> str:
    text = json.dumps(inp)
    if name in ("WebSearch", "WebFetch") or (name == "Bash" and re.search(r"\b(curl|wget|git clone)\b", text)):
        return "research"
    if name == "Bash" and re.search(r"python", text):
        return "adapter training" if re.search(r"lora|adapter|distil|train", text, re.I) else "analysis"
    if name in ("Read", "Grep", "Glob", "Bash") and "library/" in text:
        return "library reading"
    return "thinking and coding"


def breakdown(events: Path) -> dict[str, float]:
    """Time between two events goes to the oldest tool still running, or to thinking and coding. Approximate. Lessons are left out."""
    out, running, last = dict.fromkeys(KINDS, 0.0), {}, None
    for line in events.read_text().splitlines() if events.exists() else []:
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        ts, ev = rec["ts"], rec["ev"]
        if ev.get("type") == "driver":                       # a new turn: the pause before it is not agent time
            running, last = {}, ts
            if ev["message"].startswith("The task is over"):
                break
            continue
        if last is not None:
            out[next(iter(running.values()), "thinking and coding")] += ts - last
        last = ts
        content = (ev.get("message") or {}).get("content") if ev.get("type") in ("assistant", "user") else None
        for part in content if isinstance(content, list) else []:
            if part.get("type") == "tool_use":
                running[part["id"]] = kind(part["name"], part.get("input") or {})
            elif part.get("type") == "tool_result":
                running.pop(part.get("tool_use_id"), None)
        if ev.get("type") == "result":
            last = None
    return out


def score(path: Path) -> tuple[int, int] | None:
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    return d["successes"], d["n"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="main")
    a = p.parse_args()
    held, out = ABL / "heldout" / a.run, ABL / "report" / a.run
    out.mkdir(parents=True, exist_ok=True)
    rows, times = [], []
    for t in load_tasks():
        name = f"{t['suite']}__{t['task']}"
        frozen = score(held / "frozen" / name / "summary.json")
        for arm in ARMS:
            d = folder(a.run, arm, t)
            if not (d / "results.json").exists():
                continue
            r = json.loads((d / "results.json").read_text())
            for k, c in r["checkpoints"].items():
                s = frozen if c["program"] is None else score(held / d.name / str(c["program"]) / name / "summary.json")
                rows.append({"phase": t["phase"], "suite": t["suite"], "task": t["task"], "arm": arm, "after_fixes": int(k), "program": c["program"],
                             "successes": s and s[0], "episodes": s and s[1], "frozen": frozen and frozen[0], "training_min": round(c["training_s"] / 60, 1),
                             "ready_min": round(c.get("program_ready_s", c["training_s"]) / 60, 1), "practice": c.get("practice"), "stop": r["stop_reason"]})
            b = breakdown(d / "events.jsonl")
            times.append((t, arm, r, b))
    if not rows:
        print("no finished sessions")
        return 1
    with (out / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    show = lambda v, n: "not tested" if v is None else f"{v}/{n}"
    md = [f"# Skill library ablation: run {a.run}", "", "Held-out success on 30 starting states. Training time = agent working time + practice time.", ""]
    for phase, title in (("ablation", "Ablation tasks (best program by practice score)"), ("heldout", "Held-out tasks (0 fixes = zero-shot)")):
        part = [r for r in rows if r["phase"] == phase]
        points = sorted({r["after_fixes"] for r in part})
        md += [f"## {title}", "", "| Task | Frozen | Arm | " + " | ".join(f"{k} fixes" for k in points) + " | Final program ready at |", "|---" * (len(points) + 4) + "|"]
        for key in dict.fromkeys((r["suite"], r["task"], r["arm"]) for r in part):
            mine = {r["after_fixes"]: r for r in part if (r["suite"], r["task"], r["arm"]) == key}
            last = mine[max(mine)]
            md.append(f"| {key[0]} {key[1]} | {show(last['frozen'], 30)} | {ARMS[key[2]]} | "
                      + " | ".join(f"{show(mine[k]['successes'], mine[k]['episodes'])} ({mine[k]['training_min']:.0f} min)" for k in points) + f" | {last['ready_min']:.0f} min |")
        md.append("")
    md += ["## Where the time went (minutes)", "", "The split of the agent's time is approximate; the totals are exact.", "",
           "| Task | Arm | " + " | ".join(KINDS) + " | Agent total | Practice | Fixes used | Stopped because |", "|---" * (len(KINDS) + 6) + "|"]
    for t, arm, r, b in times:
        last = list(r["checkpoints"].values())[-1]
        n = len(json.loads((folder(a.run, arm, t) / "state.json").read_text())["attempts"])
        md.append(f"| {t['suite']} {t['task']} | {ARMS[arm]} | " + " | ".join(f"{b[k] / 60:.1f}" for k in KINDS)
                  + f" | {r['agent_s'] / 60:.1f} | {r['practice_s'] / 60:.1f} | {max(0, n - 1)} | {r['stop_reason']} |")
    md += ["", "One run per task and arm: a gap below about 8-9 successes on one task can be noise, and larger gaps can still be agent luck."]
    (out / "report.md").write_text("\n".join(md) + "\n")
    plots(rows, out)
    print(f"wrote {out}")
    return 0


def plots(rows: list[dict], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colour, mark = {"lib": "#1f5f8b", "nolib": "#d1752b"}, {"lib": "o", "nolib": "s"}
    tasks = list(dict.fromkeys((r["phase"], r["suite"], r["task"]) for r in rows))
    for x, label, name in (("training_min", "Training time (min)", "success_time"), ("after_fixes", "Fixes allowed", "success_fixes")):
        fig, axes = plt.subplots(2, 3, figsize=(11, 6.5), sharey=True, sharex=True, squeeze=False)
        for phase, line in zip(("ablation", "heldout"), axes):
            mine = [t for t in tasks if t[0] == phase]
            for ax in line[len(mine):]:
                ax.set_visible(False)
            for ax, t in zip(line, mine):
                part = [r for r in rows if (r["phase"], r["suite"], r["task"]) == t and r["successes"] is not None]
                for arm in ARMS:
                    pts = sorted((r[x], r["after_fixes"], r["successes"]) for r in part if r["arm"] == arm)
                    ax.plot([q[0] for q in pts], [q[2] for q in pts], color=colour[arm], marker=mark[arm], label=ARMS[arm], lw=1.8, ms=6)
                if part and part[0]["frozen"] is not None:
                    ax.axhline(part[0]["frozen"], color="#777777", ls="--", lw=1.2, label="Frozen policy")
                ax.set_title(f"{'Ablation' if phase == 'ablation' else 'Held-out'}: {t[1].removeprefix('libero_10_')} {t[2]}", fontsize=10)
                ax.set_ylim(-1, 31)
                ax.grid(alpha=0.25)
                ax.tick_params(labelbottom=True)
        for ax in axes[:, 0]:
            ax.set_ylabel("Held-out successes (of 30)")
        for ax in axes[1]:
            ax.set_xlabel(label)
        handles, names = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, names, loc="upper center", ncol=3, frameon=False)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(out / f"{name}.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
