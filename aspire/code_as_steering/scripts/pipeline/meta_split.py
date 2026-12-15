#!/usr/bin/env python3
"""Fixed meta-train / meta-test split for the meta-learning phase (written before any baseline was looked at).

  .venv/bin/python scripts/pipeline/meta_split.py          # writes outputs/meta/split.json and prompts/meta_split.md

- LIBERO-90: split by SCENE (every third scene in sorted order is meta-test), so meta-test scenes are never seen.
- *_task (LIBERO-PRO new goals in trained scenes): split by instruction, so tasks with the same instruction (duplicates in
  LIBERO-PRO) fall on the same side; a stable hash of the normalised instruction sends about a third to meta-test.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
from libero import benchmark  # noqa: E402

from harness.rollout import load_task  # noqa: E402

TASK_SUITES = ["libero_goal_task", "libero_spatial_task", "libero_object_task", "libero_10_task"]


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def main() -> None:
    split = {"meta_train": [], "meta_test": []}
    b90 = benchmark.get_benchmark_dict()["libero_90"]()
    names = [b90.get_task(i).name for i in range(b90.n_tasks)]
    scenes = sorted({re.match(r"([A-Z_]+SCENE\d+)_", n).group(1) for n in names})
    test_scenes = {s for k, s in enumerate(scenes) if k % 3 == 2}
    for i, n in enumerate(names):
        scene = re.match(r"([A-Z_]+SCENE\d+)_", n).group(1)
        split["meta_test" if scene in test_scenes else "meta_train"].append(
            {"suite": "libero_90", "task": i, "scene": scene, "instruction": load_task("libero_90", i).instruction})
    for suite in TASK_SUITES:
        n = benchmark.get_benchmark_dict()[suite]().n_tasks
        for i in range(n):
            ins = load_task(suite, i).instruction
            h = int(hashlib.md5(norm(ins).encode()).hexdigest(), 16) % 3
            split["meta_test" if h == 0 else "meta_train"].append({"suite": suite, "task": i, "instruction": ins})
    split["test_scenes_libero_90"] = sorted(test_scenes)
    out = HERE / "outputs" / "meta"
    out.mkdir(parents=True, exist_ok=True)
    (out / "split.json").write_text(json.dumps(split, indent=1) + "\n")
    test = split["meta_test"]
    lines = ["META-TEST (held out: never record, run, look at or adapt on these; evaluated only by the operator at the end):",
             "- libero_90 scenes: " + ", ".join(sorted(test_scenes)) + " (every libero_90 task in these scenes)",
             "- " + ", ".join(f"{t['suite']} {t['task']}" for t in test if t["suite"] != "libero_90")]
    (HERE / "prompts" / "meta_split.md").write_text("\n".join(lines) + "\n")
    print(f"meta-train {len(split['meta_train'])} tasks, meta-test {len(test)} tasks; test scenes {sorted(test_scenes)}")


if __name__ == "__main__":
    main()
