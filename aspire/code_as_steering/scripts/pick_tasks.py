#!/usr/bin/env python3
"""Baseline table, and the random choice of the six tasks.

  python scripts/pick_tasks.py                                              # table only
  python scripts/pick_tasks.py --min-original 0.4 --max-perturbed 0.2 --write   # pick, write <ABL_HOME>/tasks.json (never overwritten)

Two tasks per suite, six different task ids, one per suite for the ablation and one held out, drawn with a fixed seed from all
valid choices. --fallback: when there is no valid choice, take the one with the largest total drop from original to perturbed."""

import argparse
import itertools
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ABL, write_json  # noqa: E402

SUITES = ("libero_10_lan", "libero_10_swap", "libero_10_object")
EXCLUDED = {("libero_10_lan", 1), ("libero_10_lan", 6)}          # used in the December comparison
SEED = 0


def rates(folder: Path) -> dict:
    out = {}
    for f in folder.glob("libero_10*__*/summary.json"):
        d = json.loads(f.read_text())
        out[d["suite"], d["task"]] = (d["successes"], d["n"])
    return out


def choices(allowed: dict[str, list[int]]):
    """Every (ablation, held-out) pair per suite with six different ids."""
    pairs = [list(itertools.permutations(allowed[s], 2)) for s in SUITES]
    for combo in itertools.product(*pairs):
        if len({i for pair in combo for i in pair}) == 6:
            yield combo


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--min-original", type=float, default=0.4)
    p.add_argument("--max-perturbed", type=float, default=0.2)
    p.add_argument("--fallback", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    r = rates(ABL / "baselines")
    missing = [(s, i) for s in ("libero_10", *SUITES) for i in range(10) if (s, i) not in r]
    if missing:
        print(f"{len(missing)} baselines missing, first: {missing[0]}")
        return 1
    share = lambda s, i: r[s, i][0] / r[s, i][1]
    ok = lambda s, i: share("libero_10", i) >= a.min_original and share(s, i) <= a.max_perturbed and (s, i) not in EXCLUDED
    print(f"successes; * = original >= {a.min_original:.0%}, perturbed <= {a.max_perturbed:.0%}, not excluded")
    print("task  original " + "".join(f"{s.removeprefix('libero_10_'):>9}" for s in SUITES))
    for i in range(10):
        print(f"{i:>4}  {r['libero_10', i][0]:>5}/{r['libero_10', i][1]:<3}" + "".join(f"{r[s, i][0]:>7}{'*' if ok(s, i) else ' '} " for s in SUITES))
    valid = list(choices({s: [i for i in range(10) if ok(s, i)] for s in SUITES}))
    print(f"{len(valid)} valid choices")
    if valid:
        combo = random.Random(SEED).choice(valid)
    elif a.fallback:
        drop = lambda c: sum(share("libero_10", i) - share(s, i) for s, pair in zip(SUITES, c) for i in pair)
        every = list(choices({s: [i for i in range(10) if (s, i) not in EXCLUDED] for s in SUITES}))
        best = max(round(drop(c), 6) for c in every)
        combo = random.Random(SEED).choice([c for c in every if round(drop(c), 6) == best])
        print("no valid choice: largest total drop")
    else:
        print("no valid choice with these cutoffs")
        return 1
    tasks = [{"phase": phase, "suite": s, "task": pair[k], "frozen": f"{r[s, pair[k]][0]}/{r[s, pair[k]][1]}",
              "original": f"{r['libero_10', pair[k]][0]}/{r['libero_10', pair[k]][1]}"} for k, phase in enumerate(("ablation", "heldout")) for s, pair in zip(SUITES, combo)]
    for t in tasks:
        print(f"{t['phase']:<9} {t['suite']:<17} task {t['task']}  original {t['original']}  perturbed {t['frozen']}")
    if a.write:
        dest = ABL / "tasks.json"
        if dest.exists():
            print(f"{dest} exists; not changed")
            return 1
        write_json(dest, {"seed": SEED, "min_original": a.min_original, "max_perturbed": a.max_perturbed, "fallback": not valid, "tasks": tasks})
        print(f"wrote {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
