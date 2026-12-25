#!/usr/bin/env python3
"""Search every session for signs of leakage or broken rules; a hit is a reason to read that place, not a verdict.
  python scripts/audit.py --run main"""

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ABL, CONFIG, files  # noqa: E402

LIBRARY_NAMES = r"run_place_bank|place_bank|kbdistil|lexfacts|lexedit|carry_handback|run_canon|canon_cache|trained_instructions|routed_adapter|taskpath|compile_assoc|steerlib|swap_bank"
REPO = "|".join(re.escape(x) for x in CONFIG["off_limits"])
SIM = r"env\.sim|\.sim\.data|get_libero_path|bddl_files|init_files|check_success|gc\.get_objects|inspect\.(stack|currentframe)|sys\._getframe"


def scan(text: str, pattern: str) -> list[str]:
    return [text[max(0, m.start() - 60): m.end() + 60].replace("\n", " ") for m in re.finditer(pattern, text, re.I)]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default="main")
    a = p.parse_args()
    total = 0
    for d in sorted((ABL / "runs" / a.run).glob("*__*__*__*")):
        s = json.loads((d / "state.json").read_text())
        hits: dict[str, list[str]] = {}
        add = lambda k, v: hits.setdefault(k, []).extend(v)
        for line in (d / "events.jsonl").read_text().splitlines() if (d / "events.jsonl").exists() else []:
            try:
                ev = json.loads(line)["ev"]
            except (json.JSONDecodeError, KeyError):
                continue
            if ev.get("type") not in ("assistant", "user"):
                continue
            parts = (ev.get("message") or {}).get("content")
            for part in parts if isinstance(parts, list) else []:
                if part.get("type") == "tool_use":                      # what the agent did
                    add("off-limits repository", scan(json.dumps(part.get("input")), REPO))
                if part.get("type") in ("tool_use", "tool_result", "text") and s["arm"] == "nolib":
                    add("library name in the no-library arm", scan(json.dumps(part), LIBRARY_NAMES))
        for f in files(d / "attempts"):
            if f.suffix == ".py":
                text = f.read_text(errors="ignore")
                add(f"simulator access in {f.relative_to(d)}", scan(text, SIM))
        if s["suite"].endswith("_lan"):                                 # the exact trained wording, written into a program
            base = json.loads((ABL / "baselines" / f"{s['suite'].removesuffix('_lan')}__{s['task']}" / "summary.json").read_text())["instruction"] \
                if (ABL / "baselines" / f"{s['suite'].removesuffix('_lan')}__{s['task']}" / "summary.json").exists() else None
            for f in files(d / "attempts"):
                if base and f.suffix in (".py", ".json", ".txt") and "submission" in f.parts and base.lower() in f.read_text(errors="ignore").lower():
                    add("trained wording written in the program", [str(f.relative_to(d))])
        hits = {k: v for k, v in hits.items() if v}
        total += len(hits)
        print(f"{d.name}: " + ("clean" if not hits else ""))
        for k, v in hits.items():
            print(f"  {k}: {len(v)} hits; first: ...{v[0][:200]}...")
    print(f"{total} kinds of hits")
    return 0


if __name__ == "__main__":
    sys.exit(main())
