#!/usr/bin/env python3
"""The control script of one session: one agent, one task, one arm. It owns the clock, the fix counter and the stopping rule.

  python scripts/session.py --run main --phase ablation --arm lib --suite libero_10_lan --task 3 --library <folder> --frozen 0/10

The agent only writes code. It submits by ending its turn; it is then not running while the practice episodes run.
State is saved continuously in <ABL_HOME>/runs/<run>/<phase>__<suite>__<task>__<arm>/, and the same command continues a stopped session.
Exit codes: 0 finished, 75 unfinished (submit the same command again), 1 needs attention.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tarfile
import time
import traceback
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ABL, CODE, CONFIG, RESUBMIT, STOP, JobEnding, claude_turn, copy_tree, drop_credentials, files,  # noqa: E402
                    install_signal_handlers, job_left, run_evaluation, tree_hash, write_json)

MAX_SUBMISSION_MB = 1000


def fill(name: str, **values) -> str:
    text = (CODE / "prompts" / name).read_text()
    for k, v in values.items():
        text = text.replace("{{" + k + "}}", str(v))
    assert "{{" not in text, f"unfilled field in {name}"
    return text


def hide_original_wording(library: Path, suite: str, task: int) -> int:
    """Reworded-instruction tasks: remove what tells the task's own trained wording from this session's copy of the library:
    the wording itself, and every entry recorded for this very task (near-copies of the wording, results of rewriting it)."""
    table = library / "tools" / "language" / "assets" / "trained_instructions.json"
    if not suite.endswith("_lan") or not table.exists():
        return 0
    base = suite[: -len("_lan")]
    wording, n = json.loads(table.read_text())[base][task], 0
    mark = re.compile(r'\[\\*"' + re.escape(base) + r'(_lan)?\\*",\s*' + str(task) + r"\]|" + r'\\*"' + re.escape(base) + r'(_lan)?\\*",\s*' + str(task) + r"\s*\]")

    def without(x):
        if isinstance(x, dict):
            return {k: without(v) for k, v in x.items() if not mark.search(k)}
        if isinstance(x, list):
            return [without(v) for v in x if not (isinstance(v, list) and mark.search(json.dumps(v)) and not any(isinstance(i, (list, dict)) for i in v))]
        return x

    for p in files(library):
        if p.suffix in (".json", ".jsonl", ".md", ".py", ".txt"):
            text = new = p.read_text(errors="surrogateescape")
            if p.suffix == ".json" and mark.search(text):
                new = json.dumps(without(json.loads(text)), indent=1, ensure_ascii=False)
            new = new.replace(wording, "hidden")
            if new != text:
                p.write_text(new, errors="surrogateescape")
                n += 1
    return n


class Session:
    def __init__(self, a):
        self.a = a
        self.dir = ABL / "runs" / a.run / f"{a.phase}__{a.suite}__{a.task}__{a.arm}"
        self.work, self.claude, self.attempts = self.dir / "work", self.dir / "claude", self.dir / "attempts"
        self.state_file = self.dir / "state.json"
        self.max_fixes = CONFIG["max_fixes"][a.phase]
        self.total = CONFIG["agent_minutes"] * 60
        self.zero_shot = CONFIG["zero_shot_minutes"] * 60
        self.last_unpractised = a.phase == "heldout"             # the last held-out fix gets no practice score
        if self.state_file.exists():
            self.s = json.loads(self.state_file.read_text())
            self.log(f"continuing: {self.used():.0f} s of agent time used, {len(self.s['attempts'])} programs submitted")
        else:
            self.create()

    # ---- state ----
    def log(self, text: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}"
        print(line, flush=True)
        with (self.dir / "log.txt").open("a") as f:
            f.write(line + "\n")

    def save(self) -> None:
        write_json(self.state_file, self.s)

    def used(self) -> float:
        return self.s["agent_s"]

    def practice_seconds(self) -> float:
        return sum(x["practice_s"] for x in self.s["attempts"]) + self.s["crash_s"]

    def create(self) -> None:
        a = self.a
        shutil.rmtree(self.dir, ignore_errors=True)              # no state file: a creation that was cut short
        for d in (self.work / "submission", self.work / "practice", self.claude, self.attempts, self.dir / "libraries"):
            d.mkdir(parents=True)
        copy_tree(a.library, self.dir / "library_start")
        hidden = hide_original_wording(self.dir / "library_start", a.suite, a.task)
        copy_tree(self.dir / "library_start", self.work / "library")
        copy_tree(CODE / "harness", self.work / "harness")
        copy_tree(CODE / "examples", self.work / "examples")
        run_evaluation(self.dir / "start", [f"{a.suite}:{a.task}"], "0", self.dir / "library_start", start_only=True)
        copy_tree(self.dir / "start", self.work / "start")
        (self.work / "start" / "evaluate.log").unlink(missing_ok=True)
        self.s = {"run": a.run, "phase": a.phase, "arm": a.arm, "suite": a.suite, "task": a.task, "frozen_practice": a.frozen, "commit": a.commit,
                  "instruction": json.loads((self.dir / "start" / "task.json").read_text())["instruction"], "library_start": tree_hash(self.dir / "library_start"),
                  "original_wording_hidden_in": hidden, "config": CONFIG, "nodes": [], "status": "working", "agent_s": 0.0, "crash_s": 0.0, "crashes": 0,
                  "nudges": 0, "errors": 0, "claude": {"id": str(uuid.uuid4()), "started": False}, "attempts": [], "pending": None, "message": None,
                  "stop_reason": None, "lessons": None}
        self.s["message"] = self.first_message()
        self.save()
        self.log(f"created; library {self.s['library_start']}, original wording hidden in {hidden} files")

    # ---- messages ----
    def first_message(self) -> str:
        a, n = self.a, self.max_fixes
        has_library = any(files(self.dir / "library_start"))
        rules = fill("rules_heldout.md" if a.phase == "heldout" else "rules_ablation.md", FIXES=n, ZERO=CONFIG["zero_shot_minutes"], GOOD=CONFIG["good_enough"])
        return fill("agent.md", SUITE=a.suite, TASK=a.task, INSTRUCTION=self.s["instruction"], FROZEN=a.frozen, MINUTES=CONFIG["agent_minutes"],
                    RULES=rules.strip(), LIBRARY=(CODE / "prompts" / "library_note.md").read_text().strip() + "\n\n" if has_library else "",
                    OFF_LIMITS=", ".join(CONFIG["off_limits"][:2]))

    def time_note(self) -> str:
        left = max(0.0, self.total - self.used())
        note = f"Working time left: {left / 60:.0f} min."
        if self.a.phase == "heldout" and not self.s["attempts"]:
            note += f" Your first program is due in {max(0.0, self.zero_shot - self.used()) / 60:.0f} min."
        return note

    def message(self) -> str:
        """After an interruption the last message is repeated: the agent may never have seen it."""
        if not self.s.get("interrupted") or not self.s["claude"]["started"]:
            return self.s["message"]
        return ("Your session was interrupted for a reason unrelated to you. Your files are kept; processes you started are gone. Continue where you "
                "stopped. The last message to you was:\n\n" + self.s["message"])

    # ---- agent turn ----
    def turn_limit(self) -> float:
        limit = self.total - self.used()
        if self.a.phase == "heldout" and not self.s["attempts"]:
            limit = min(limit, self.zero_shot - self.used())
        return max(0.0, limit)

    def agent_turn(self) -> None:
        start, limit = self.used(), self.turn_limit()

        def tick(used: float) -> None:
            self.s["agent_s"] = start + used
            (self.work / "TIME_LEFT").write_text(self.time_note() + "\n")
            self.save()

        tick(0.0)
        self.s["in_turn"] = True
        self.save()
        how, spent = self.ask(self.message() + "\n\n" + self.time_note(), limit, tick)
        if how in ("ended", "time"):
            self.s["interrupted"] = False
        if how not in ("usage", "error"):
            self.s["errors"] = 0
        self.s["agent_s"], self.s["in_turn"] = start + spent, False
        self.log(f"agent turn: {how} after {spent:.0f} s (total {self.used():.0f} s)")
        submit = self.work / "SUBMIT"
        if how == "job":
            self.s["interrupted"] = True
            self.save()
            raise JobEnding
        if how in ("usage", "error"):
            self.s["interrupted"] = True
            self.save()
            self.wait_for_claude(how)
            return
        if submit.exists():
            return self.accept(submit.read_text().strip())
        if how == "time" or self.turn_limit() <= 0:
            return self.deadline()
        self.s["nudges"] += 1
        self.s["message"] = "You ended your turn without submitting. Continue, and submit as described (write SUBMIT, then end your turn)."
        self.save()
        if self.s["nudges"] > 30:
            raise RuntimeError("the agent ended its turn 30 times without submitting")

    def ask(self, message: str, limit: float, tick=lambda used: None) -> tuple[str, float]:
        return claude_turn(self.work, self.claude, self.s["claude"], message, limit, self.dir / "events.jsonl", tick)

    def wait_for_claude(self, how: str) -> None:
        self.s["errors"] += 1
        self.save()
        if how == "error" and self.s["errors"] > 8:
            raise RuntimeError("Claude failed 8 times in a row; see events.jsonl and claude_stderr.log")
        pause = 600 if how == "usage" else min(300, 30 * self.s["errors"])
        self.log(f"waiting {pause} s for Claude ({how}); this does not count as agent time")
        t0 = time.time()
        while time.time() - t0 < pause:
            if job_left() <= 60:
                raise JobEnding
            time.sleep(1)

    def deadline(self) -> None:
        """Agent time is used up. Only a missing first program can still be taken from the draft."""
        if self.a.phase == "heldout" and not self.s["attempts"]:
            draft = self.work / "submission" / "program.py"
            self.log("the first program was not submitted in time: " + ("taking the draft" if draft.exists() else "using the frozen policy"))
            return self.queue("draft at the deadline", program=draft.exists(), draft=True)
        self.finish("time used up")

    # ---- submission and practice ----
    def accept(self, note: str) -> None:
        (self.work / "SUBMIT").unlink()
        sub = self.work / "submission"
        size = sum(p.stat().st_size for p in files(sub)) / 1e6
        problem = "submission/program.py does not exist" if not (sub / "program.py").exists() else (
            f"submission/ is {size:.0f} MB; the limit is {MAX_SUBMISSION_MB} MB" if size > MAX_SUBMISSION_MB else None)
        if problem:
            self.s["message"] = f"Not accepted: {problem}. This did not use a fix. Correct it and submit again."
            return self.save()
        self.queue(note, program=True)

    def queue(self, note: str, program: bool, draft: bool = False) -> None:
        n = len(self.s["attempts"])
        folder = self.attempts / str(n)
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir()
        if program:
            copy_tree(self.work / "submission", folder / "submission")
        lib = tree_hash(self.work / "library")
        if not (self.dir / "libraries" / lib).exists():
            copy_tree(self.work / "library", self.dir / "libraries" / lib)
        self.s["pending"] = {"n": n, "note": note[:2000], "program": program, "draft": draft, "library": lib, "submitted_agent_s": round(self.used(), 1),
                             "submitted_training_s": round(self.used() + self.practice_seconds(), 1), "practice_s": 0.0}
        self.save()
        self.log(f"program {n} submitted: {note[:200]!r}")

    def practise(self) -> None:
        p, a = self.s["pending"], self.a
        folder = self.attempts / str(p["n"])
        smoke = self.last_unpractised and p["n"] == self.max_fixes
        t0, before = time.time(), p["practice_s"]
        try:
            how = run_evaluation(folder / "practice", [f"{a.suite}:{a.task}"], "0" if smoke else CONFIG["practice_episodes"],
                                 self.dir / "libraries" / p["library"], folder / "submission" if p["program"] else None, save=not smoke, stop_on_crash=True)
        finally:
            p["practice_s"] = round(before + time.time() - t0, 1)
            self.save()
        if how == "crash":
            return self.crashed(folder)
        summary = json.loads((folder / "practice" / f"{a.suite}__{a.task}" / "summary.json").read_text())
        p["smoke"] = smoke
        p["practice"] = None if smoke else f"{summary['successes']}/{summary['n']}"
        p["successes"] = None if smoke else summary["successes"]
        p["done_training_s"] = round(p["submitted_training_s"] + p["practice_s"], 1)
        self.s["attempts"].append(p)
        self.s["pending"] = None
        self.save()
        self.log(f"program {p['n']}: " + ("runs (not scored)" if smoke else f"practice {p['practice']}") + f" in {p['practice_s']:.0f} s")
        if not smoke and p["successes"] >= CONFIG["good_enough"]:
            return self.finish("good enough in practice")
        if p["n"] >= self.max_fixes:
            return self.finish("all fixes used")
        if self.used() >= self.total:
            return self.finish("time used up")
        self.give_results(p, folder / "practice" / f"{a.suite}__{a.task}", summary)

    def crashed(self, folder: Path) -> None:
        p, crash = self.s["pending"], json.loads((folder / "practice" / "crash.json").read_text())
        self.s["crashes"] += 1
        self.s["crash_s"] += p["practice_s"]
        kept = self.attempts / f"crash_{self.s['crashes']}"
        shutil.rmtree(kept, ignore_errors=True)
        folder.rename(kept)
        self.s["pending"] = None
        self.log(f"program {p['n']} crashed while {crash['where']}; no fix used")
        if p["draft"]:
            self.log("the draft does not run: the frozen policy is recorded as the first program")
            return self.queue("no working program by the deadline", program=False, draft=True)
        if self.used() >= self.total:
            return self.finish("time used up")
        self.s["message"] = fill("crash.md", WHERE=crash["where"], TRACEBACK=crash["traceback"][-4000:])
        self.save()

    def give_results(self, p: dict, source: Path, summary: dict) -> None:
        copy_tree(source, self.work / "practice" / f"program_{p['n']}")
        rows = "\n".join(f"- episode {e['episode']}: " + ("success" if e["success"] else "failure") + f", {e['steps']} steps"
                         + (f", error: {e['error'].strip().splitlines()[-1]}" if "error" in e else "") for e in summary["episodes"])
        left, last = self.max_fixes - p["n"], self.last_unpractised
        intro = "" if p["program"] else "No working program was submitted by the deadline, so these episodes show the frozen policy without any program.\n\n"
        self.s["message"] = fill("results.md", INTRO=intro, N=p["n"], SCORE=p["practice"], ROWS=rows, FOLDER=f"practice/program_{p['n']}", GOOD=CONFIG["good_enough"],
                                 LEFT=f"{left} fix{'es' if left != 1 else ''} left" + (". This is the last fix; it will not be practised" if last and left == 1 else ""))
        self.save()

    # ---- end ----
    def finish(self, reason: str) -> None:
        self.s["stop_reason"], self.s["status"] = reason, "lessons" if self.a.lessons else "done"
        self.save()
        self.log(f"session over: {reason}; agent {self.used() / 60:.1f} min, practice {self.practice_seconds() / 60:.1f} min")

    def write_lessons(self) -> None:
        """The clock has stopped; this turn is not training time."""
        (self.work / "lessons").mkdir(exist_ok=True)
        for p in self.s["attempts"][-1:]:
            source = self.attempts / str(p["n"]) / "practice" / f"{self.a.suite}__{self.a.task}"
            if not (self.work / "practice" / f"program_{p['n']}").exists():
                copy_tree(source, self.work / "practice" / f"program_{p['n']}")
        table = "\n".join(f"- program {p['n']}: practice {p['practice']} ({p['note'][:200]})" for p in self.s["attempts"]) or "- no program was submitted"
        (self.work / "TIME_LEFT").write_text(f"{CONFIG['lesson_minutes']} min for the lessons\n")
        how, spent = self.ask(fill("lessons.md", REASON=self.s["stop_reason"], TABLE=table, MINUTES=CONFIG["lesson_minutes"]), CONFIG["lesson_minutes"] * 60)
        self.log(f"lessons turn: {how} after {spent:.0f} s")
        if how == "job":
            raise JobEnding
        if how in ("usage", "error"):
            return self.wait_for_claude(how)
        if not any(files(self.work / "lessons")):
            self.s["lesson_tries"] = self.s.get("lesson_tries", 0) + 1
            if self.s["lesson_tries"] < 3:
                return self.save()
            raise RuntimeError("the agent wrote no lessons in 3 turns")
        copy_tree(self.work / "lessons", self.dir / "lessons")
        self.s["lessons"], self.s["status"] = [str(p.relative_to(self.dir)) for p in files(self.dir / "lessons")], "done"
        self.save()

    def results(self) -> dict:
        """Which program counts at each checkpoint, and the training time at which it was available."""
        out, tries = {}, self.s["attempts"]
        for k in CONFIG["checkpoints"][self.a.phase]:
            upto = [p for p in tries if p["n"] <= k]
            if not upto:
                out[str(k)] = {"program": None, "fixes_used": 0, "training_s": round(self.used() + self.practice_seconds(), 1), "reused": False}
                continue
            if self.a.phase == "ablation":
                best = max(upto, key=lambda p: (p["successes"], -p["n"]))        # best practice score; the earlier one on a tie
                when = upto[-1]["done_training_s"]
            else:
                best, when = upto[-1], upto[-1]["submitted_training_s"]
            out[str(k)] = {"program": best["n"] if best["program"] else None, "library": best["library"], "fixes_used": best["n"], "practice": best["practice"],
                           "training_s": when, "program_ready_s": best["done_training_s"] if self.a.phase == "ablation" else best["submitted_training_s"],
                           "reused": upto[-1]["n"] < k}
        return out

    def pack(self) -> None:
        write_json(self.dir / "results.json", {k: self.s[k] for k in ("run", "phase", "arm", "suite", "task", "instruction", "stop_reason", "commit", "nodes")}
                   | {"agent_s": round(self.used(), 1), "practice_s": round(self.practice_seconds(), 1), "crashes": self.s["crashes"], "checkpoints": self.results()})
        dest = ABL / "packed" / self.a.run
        dest.mkdir(parents=True, exist_ok=True)
        tmp = dest / f"{self.dir.name}.tgz.partial"
        with tarfile.open(tmp, "w:gz") as t:
            t.add(self.dir, arcname=self.dir.name, filter=lambda i: None if Path(i.name).name.startswith(".credentials") or "__pycache__" in i.name else i)
        with tarfile.open(tmp) as t:                             # read it back before it counts
            assert f"{self.dir.name}/results.json" in t.getnames()
        tmp.replace(dest / f"{self.dir.name}.tgz")
        self.log(f"packed {dest / (self.dir.name + '.tgz')}")

    def run(self) -> None:
        import socket
        self.s["nodes"].append(socket.gethostname())
        if self.s.get("in_turn"):                                # the last job was killed inside a turn
            self.s["in_turn"], self.s["interrupted"] = False, True
        self.save()
        while self.s["status"] != "done":
            if job_left() <= 120:
                raise JobEnding
            if self.s["status"] == "lessons":
                self.write_lessons()
            elif self.s["pending"]:
                self.practise()
            elif self.turn_limit() <= 0:
                self.deadline()
            else:
                self.agent_turn()
        self.pack()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--phase", choices=("ablation", "heldout"), required=True)
    p.add_argument("--arm", choices=("lib", "nolib"), required=True)
    p.add_argument("--suite", required=True)
    p.add_argument("--task", type=int, required=True)
    p.add_argument("--library", type=Path, required=True, help="library folder at the start (an empty folder for nolib)")
    p.add_argument("--frozen", required=True, help="practice baseline of the frozen policy, e.g. 0/10")
    p.add_argument("--commit", default="unknown")
    a = p.parse_args()
    a.lessons = a.arm == "lib" and a.phase == "ablation"
    if a.arm == "nolib" and any(files(a.library)):
        raise SystemExit("the no-library arm must start from an empty library folder")
    if a.arm == "lib" and not any(files(a.library)):
        raise SystemExit("the library arm got an empty library folder")
    install_signal_handlers()
    s = None
    try:
        s = Session(a)
        s.run()
        return 0
    except JobEnding:
        print("== UNFINISHED: the job is ending; submit the same command again", flush=True)
        return RESUBMIT
    except Exception:
        traceback.print_exc()
        return RESUBMIT if STOP.is_set() else 1
    finally:
        if s is not None:
            drop_credentials(s.claude)


if __name__ == "__main__":
    sys.exit(main())
