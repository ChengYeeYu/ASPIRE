#!/usr/bin/env python3
"""Stored key + thresholds for a routed adapter: key of the demo's first frames under the task's instruction; hard negatives = the
first frame under the 16 library instructions sharing most words (meta-train libero_90 + trained suites, excluding the 4 --damage
tasks). TL = midpoint between the own key's lowest self-match and the highest negative; TS = 0.9 x the lowest own scene match.
  compile_route_key.py --out key.pt --instr "..." demo.npz"""
import argparse, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(HERE), str(HERE / "library")]
import torch  # noqa
from library.tools.wspace import load  # noqa
from harness.lab import Lab  # noqa
from tools.adapters import router  # noqa
from tools.weight_programs.taskpath import words  # noqa
p = argparse.ArgumentParser(); p.add_argument("files", nargs="+"); p.add_argument("--out", required=True); p.add_argument("--instr", required=True)
a = p.parse_args()
policy, lab = load()
ins = [t["instruction"] for t in json.load(open(HERE / "outputs/meta/split.json"))["meta_train"]]
tr = json.load(open(HERE / "library/tools/language/assets/trained_instructions.json"))
DAMAGE = {("libero_goal", 2), ("libero_spatial", 0), ("libero_object", 0), ("libero_10", 2)}
for s, v in tr.items():
    items = v.items() if isinstance(v, dict) else enumerate(v)
    ins += [x for k, x in items if (s, int(k)) not in DAMAGE]
others = sorted({s for s in ins if s != a.instr}, key=lambda s: -len(words(s) & words(a.instr)) / len(words(s) | words(a.instr)))[:16]
ep = Lab.load(a.files[0])
frames = [ep.obs(0), ep.obs(min(1, len(ep) - 1))]
own = [router.key(policy, o, a.instr) for o in frames]
ref = {"lang": torch.stack([k["lang"] for k in own]).mean(0), "scene": torch.stack([k["scene"] for k in own]).mean(0)}
self_l = [router.match(k, ref)[0] for k in own]; self_s = [router.match(k, ref)[1] for k in own]
neg = [router.match(router.key(policy, frames[0], o), ref)[0] for o in others]
TL = (min(self_l) + max(neg)) / 2
ref.update(TL=TL, TS=0.9 * min(self_s), self_lang=self_l, neg_lang=max(neg), hardest=others[int(torch.tensor(neg).argmax())], instr=a.instr)
torch.save(ref, a.out)
print("key", {k: v for k, v in ref.items() if k not in ("lang", "scene")})
