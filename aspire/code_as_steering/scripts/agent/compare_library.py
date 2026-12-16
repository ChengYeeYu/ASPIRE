#!/usr/bin/env python3
"""Library-transfer comparison: the same research agent, the same budget and the same unseen target tasks, once with the seed
library (before any agent work) and once with a grown library version. Arms run one after the other in isolated copies of the
project (<root>/<name>/<arm>/: own library, outputs and verification index; the .venv is shared).

  .venv/bin/python scripts/agent/compare_library.py --name object_lan --version v003 --hours 2 \
      --targets libero_object_lan:3 libero_object_lan:7
  # one arm per job (resumable: an arm that exists is continued from its JOURNAL.md):
  .venv/bin/python scripts/agent/compare_library.py --name lan10 --version current --arms seed --root ~/steer_compare ...

  --version current   snapshot library/ now (harness.versions) and use that version
  --root              where the arms live; put it outside the repository so that the agent loads no CLAUDE.md of the
                      repository and has no parent folder with the grown library
  --arms              seed, library or both (default both, in that order)

Result: each arm's library/INDEX.md (held-out verification), JOURNAL.md, and <root>/<name>/summary.md.
"""

from __future__ import annotations

import argparse
import io
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
from harness.versions import snapshot  # noqa: E402

SEED_COMMIT = "f44248d"        # library as it was when the first research agent started (seed steerlib, example, literature)
SEED_REL = "aspire/steer"       # folder of the workspace at SEED_COMMIT (renamed aspire/code_as_steering on 2026-12-15)
ARMS = ("seed", "library")


def make_arm(dest: Path, library_source: str) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("harness", "scripts", "prompts", "README.md", "constraints.txt"):
        src = HERE / name
        (shutil.copytree(src, dest / name, ignore=shutil.ignore_patterns("__pycache__")) if src.is_dir()
         else shutil.copy(src, dest / name))
    (dest / ".venv").symlink_to(HERE / ".venv")
    (dest / "outputs").mkdir(exist_ok=True)
    for f in (HERE / "outputs" / "baseline").glob("*.json"):           # frozen baselines are shared knowledge
        (dest / "outputs" / "baseline").mkdir(exist_ok=True)
        shutil.copy(f, dest / "outputs" / "baseline" / f.name)
    if library_source == "seed":
        repo = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=HERE, capture_output=True, text=True).stdout.strip()
        data = subprocess.run(["git", "archive", SEED_COMMIT, f"{SEED_REL}/library"], cwd=repo, capture_output=True,
                              check=True).stdout
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            tar.extractall(dest / "_seed")
        shutil.move(str(dest / "_seed" / SEED_REL / "library"), dest / "library")
        shutil.rmtree(dest / "_seed")
    else:
        shutil.copytree(HERE / "outputs" / "library_versions" / library_source, dest / "library")
    (dest / "library" / "INDEX.md").unlink(missing_ok=True)


def summary(root: Path, name: str, targets: str, hours: float, version: str) -> str:
    lines = [f"# Library comparison {name}", "", f"targets: {targets}; budget {hours} h per arm; grown library {version}", ""]
    for arm in ARMS:
        idx = root / arm / "library" / "INDEX.md"
        lines += [f"## {arm}", "", idx.read_text() if idx.exists() else "(no verified program)", ""]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True)
    p.add_argument("--version", required=True, help="grown library version (outputs/library_versions/<v>) or 'current'")
    p.add_argument("--hours", type=float, default=2)
    p.add_argument("--targets", nargs="+", required=True, help="suite:task")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument("--root", type=Path, default=HERE / "outputs" / "compare")
    p.add_argument("--model", default="claude-opus-5-5")
    p.add_argument("--permission-mode", help="passed to claude (unattended runs need one that never asks)")
    a = p.parse_args()
    version = snapshot("library-transfer comparison") if a.version == "current" else a.version
    root = a.root.expanduser().resolve() / a.name
    targets = ", ".join(t.replace(":", " task ") for t in a.targets)
    extra = (f"COMPARISON RUN. Your only targets are: {targets}. Ignore the TARGETS and RESERVED paragraphs above. Your library is "
             f"library/ in this working directory (read it first); you have {a.hours} hours. Make these targets succeed as often as "
             f"possible on held-out verification.\n")
    for arm in a.arms:
        dest = root / arm
        source = "seed" if arm == "seed" else version
        if not dest.exists():
            make_arm(dest, source)
        (dest / "prompts" / "explorer_extra.md").write_text(extra)
        print(f"arm {arm} ({source}) in {dest}", flush=True)
        cmd = [str(dest / ".venv" / "bin" / "python"), "scripts/agent/explore.py", "--hours", str(a.hours),
               "--session", f"compare-{a.name}-{arm}", "--max-restarts", "3", "--model", a.model,
               "--run-dir", f"experiments/compare_{a.name}"]       # fixed name: a resumed arm finds its JOURNAL.md
        if a.permission_mode:
            cmd += ["--permission-mode", a.permission_mode]
        subprocess.run(cmd, cwd=dest, check=False)
    (root / "summary.md").write_text(summary(root, a.name, targets, a.hours, version))
    print((root / "summary.md").read_text())


if __name__ == "__main__":
    main()
