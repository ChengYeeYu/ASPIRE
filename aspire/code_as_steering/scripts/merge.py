#!/usr/bin/env python3
"""After the three ablation tasks: merge the library arm's lessons into a copy of the library -> runs/<run>/library_merged.
Held-out results and the no-library arm are not shown to the agent.   python scripts/merge.py --run main --library <start library>"""

import argparse
import json
import py_compile
import shutil
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ABL, CODE, CONFIG, RESUBMIT, JobEnding, claude_turn, copy_tree, drop_credentials, files, install_signal_handlers,  # noqa: E402
                    tree_hash, write_json)
from plan import finished, folder, load_tasks  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--library", type=Path, required=True)
    a = p.parse_args()
    install_signal_handlers()
    root, dest = ABL / "runs" / a.run, ABL / "runs" / a.run / "library_merged"
    if dest.exists():
        print("already merged")
        return 0
    tasks = [t for t in load_tasks() if t["phase"] == "ablation"]
    waiting = [t for t in tasks if not finished(a.run, "lib", t)]
    if waiting:
        raise SystemExit(f"not finished yet: {waiting}")
    base, work, claude = root / "merge", root / "merge" / "work", root / "merge" / "claude"
    shutil.rmtree(base, ignore_errors=True)
    claude.mkdir(parents=True)
    work.mkdir()
    copy_tree(a.library, work / "library")
    copy_tree(CODE / "harness", work / "harness")
    (work / "new_lessons").mkdir()
    for t in tasks:
        src, out = folder(a.run, "lib", t), work / "new_lessons" / f"{t['suite']}__{t['task']}"
        copy_tree(src / "lessons", out)
        attempts = json.loads((src / "state.json").read_text())["attempts"]
        (out / "SCORES.md").write_text(f"Frozen policy: {t['frozen']}\n" + "".join(f"- program {x['n']}: practice {x['practice']}. {x['note']}\n" for x in attempts))
        (out / "programs").mkdir(exist_ok=True)
        for x in attempts:
            if x["program"]:
                copy_tree(src / "attempts" / str(x["n"]) / "submission", out / "programs" / str(x["n"]))
    session = {"id": str(uuid.uuid4()), "started": False}
    message = (CODE / "prompts" / "merge.md").read_text().replace("{{MINUTES}}", str(CONFIG["merge_minutes"]))
    try:
        how, spent = claude_turn(work, claude, session, message, CONFIG["merge_minutes"] * 60, base / "events.jsonl")
    finally:
        drop_credentials(claude)
    print(f"merge turn: {how} after {spent:.0f} s")
    if how != "ended":
        print("== NOT MERGED: submit the same command again (it starts the merge afresh)")
        return RESUBMIT
    before = {str(f.relative_to(a.library)): f.read_bytes() for f in files(a.library)}
    after = {str(f.relative_to(work / "library")): f.read_bytes() for f in files(work / "library")}
    removed, added = sorted(before.keys() - after.keys()), sorted(after.keys() - before.keys())
    changed = sorted(k for k in before.keys() & after.keys() if before[k] != after[k])
    broken = []
    for k in added + changed:
        if k.endswith(".py"):
            try:
                py_compile.compile(str(work / "library" / k), cfile="/dev/null", doraise=True)
            except py_compile.PyCompileError as err:
                broken.append(f"{k}: {err.msg.strip().splitlines()[-1]}")
    write_json(base / "changes.json", {"removed": removed, "added": added, "changed": changed, "broken": broken})
    print(json.dumps({"removed": removed, "added": added, "changed": changed, "broken": broken}, indent=1))
    if removed or broken or not (added or changed):
        print(f"== NOT MERGED: check {base}/changes.json")
        return 1
    copy_tree(work / "library", dest)
    print(f"== MERGED -> {dest} ({tree_hash(dest)})")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except JobEnding:
        sys.exit(RESUBMIT)
