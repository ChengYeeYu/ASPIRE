"""Trained-skill index (session 5): the 40 instructions the VLA was fine-tuned on, with scene keys of their first frames, plus
an experience store of tasks adapted before. Used by library/adapt.py to retrieve candidate instructions for a new task.

scene_key(frame)          pixel key of a first agentview frame (raw env orientation), 24x24 RGB, mean-centred, unit norm
SkillIndex()              trained skills: .instr[i], .keys[i] (mean over stored initial states), .name[i]
SkillIndex.scene_sim(key) cosine similarity of a scene key to every trained skill
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SKILLS = ROOT / "tools" / "retrieval" / "assets"


def scene_key(frame: np.ndarray, size: int = 24) -> np.ndarray:
    f = np.asarray(frame, dtype=np.float32)
    h, w = f.shape[:2]
    f = f[: h - h % size, : w - w % size].reshape(size, h // size, size, w // size, 3).mean((1, 3))
    v = (f - f.mean((0, 1), keepdims=True)).ravel()
    return v / (np.linalg.norm(v) + 1e-9)


class SkillIndex:
    def __init__(self, path: Path = SKILLS / "trained_first_frames.npz"):
        d = np.load(path)
        names = [str(n) for n in d["names"]]
        tasks = sorted({n.rsplit(":", 1)[0] for n in names}, key=names.index if False else None)
        self.name, self.instr, self.keys = [], [], []
        for t in dict.fromkeys(n.rsplit(":", 1)[0] for n in names):
            idx = [i for i, n in enumerate(names) if n.rsplit(":", 1)[0] == t]
            k = np.mean([scene_key(d["frames"][i]) for i in idx], 0)
            self.name.append(t); self.instr.append(str(d["instr"][idx[0]])); self.keys.append(k / np.linalg.norm(k))
        self.keys = np.stack(self.keys)

    def scene_sim(self, key: np.ndarray) -> np.ndarray:
        return self.keys @ key


# ---------------------------------------------------------------- text: goal words and coverage
STOP = set("the a an and it on in of to up both them its into onto inside at with from then".split())
VERBS = {"put": "put", "place": "put", "pick": "put", "turn": "turn", "open": "open", "close": "close", "push": "push",
         "stack": "stack", "set": "put", "move": "put"}


def words(instr: str) -> list[str]:
    out = []
    for w in instr.lower().replace(",", " ").replace(".", " ").split():
        if w in STOP:
            continue
        w = VERBS.get(w, w)
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]                                   # plural -> singular (pots -> pot)
        out.append(w)
    return out


def weight(w: str) -> float:
    return 0.5 if w in VERBS.values() else 1.0


def coverage(new: str, cand: str) -> float:
    """Weighted fraction of the new instruction's goal words that the candidate also contains."""
    W, C = words(new), set(words(cand))
    tot = sum(weight(w) for w in W)
    return sum(weight(w) for w in W if w in C) / max(tot, 1e-9)


def normalise(instr: str) -> str:
    """General English -> training dialect: lowercase; 'pick the X' -> 'pick up the X'."""
    s = " ".join(instr.strip().rstrip(".").split()).lower()
    if s.startswith("pick ") and not s.startswith("pick up"):
        s = "pick up " + s[5:]
    return s


SAME_SCENE = 0.93


def candidates(instr: str, key: np.ndarray | None, index: "SkillIndex", k: int = 6, extra: list | None = None) -> list[dict]:
    """Ranked candidate plans for a new instruction: each {"plan": [sub-instructions], "score", "why"}.
    In-scene trained skills (scene key similarity >= SAME_SCENE) are scored by goal-word coverage (supersets of the new
    goal = composites whose execution passes through it); pairs of in-scene skills when they jointly cover more; the
    normalised original instruction always. extra: experience-store entries [{"plan", "instr", "key"}] (tasks solved before),
    scored the same way (text coverage of the stored instruction x scene similarity)."""
    sims = index.scene_sim(key) if key is not None else np.ones(len(index.instr))
    inscene = [i for i in range(len(index.instr)) if sims[i] >= SAME_SCENE]
    pool = inscene if inscene else list(range(len(index.instr)))
    out = []
    for i in pool:
        c = coverage(instr, index.instr[i])
        extra_w = len(set(words(index.instr[i])) - set(words(instr)))
        s = c - 0.02 * extra_w + (0.0 if inscene else 0.5 * (sims[i] - 1))
        out.append({"plan": [index.instr[i]], "score": round(float(s), 3), "why": f"trained {index.name[i]} sim {sims[i]:.2f} cov {c:.2f}"})
    best1 = max([o["score"] for o in out], default=0)
    if inscene:
        nw = words(instr)
        for i in inscene:
            for j in inscene:
                if i == j:
                    continue
                c = coverage(instr, index.instr[i] + " " + index.instr[j])
                if c < best1 + 0.1:
                    continue
                Wi, Wj = set(words(index.instr[i])), set(words(index.instr[j]))
                nouns = [w for w in nw if w not in VERBS.values()]
                if not any(w in Wi and w not in Wj for w in nouns) or not any(w in Wj and w not in Wi for w in nouns):
                    continue                             # each skill must bring an object/place word of its own
                extra_w = len((Wi | Wj) - set(nw))
                # order: the skill whose words appear first in the new instruction goes first
                pos = lambda s: min([nw.index(w) for w in words(s) if w in nw and w not in VERBS.values()] or [99])
                if pos(index.instr[i]) >= pos(index.instr[j]) and not (pos(index.instr[i]) == pos(index.instr[j]) and i < j):
                    continue
                out.append({"plan": [index.instr[i], index.instr[j]], "score": round(float(c - 0.1 - 0.02 * extra_w), 3),
                            "why": f"pair {index.name[i]}+{index.name[j]} cov {c:.2f}"})
    for e in extra or []:
        sim = float(e["key"] @ key) if key is not None else 1.0
        c = coverage(instr, e["instr"])
        if sim >= SAME_SCENE and c > 0.5:            # a related task solved before in this scene: its plan ...
            out.append({"plan": e["plan"], "score": round(c + 0.05, 3), "why": f"experience '{e['instr']}' sim {sim:.2f} cov {c:.2f}",
                        "adapters": [e.get("plan_adapter")]})
            lr = e.get("learned")
            if e.get("adapter") and lr and lr[0] > 0:   # ... and its learned skill (adapter) under the NEW instruction (transfer)
                out.append({"plan": [normalise(instr)], "score": round(c + 0.04, 3), "adapters": [e["adapter"]],
                            "why": f"learned adapter of '{e['instr']}' ({lr[0]}/{lr[1]}) sim {sim:.2f} cov {c:.2f}"})
    out.sort(key=lambda o: -o["score"])
    seen, ranked = set(), []
    for o in out:
        t = json.dumps([o["plan"], (o.get("adapters") or [None])[0]])
        if t not in seen:
            seen.add(t); ranked.append(o)
    orig = normalise(instr)
    ranked = [o for o in ranked if o["plan"] != [orig] or (o.get("adapters") or [None])[0]][: k]
    return ranked + [{"plan": [orig], "score": 0.0, "why": "original (normalised)"}]


def vocab(index: "SkillIndex") -> set:
    return {w for s in index.instr for w in s.lower().split()}


def prune_oov(instr: str, index: "SkillIndex") -> str:
    """Drop modifiers the policy never saw before a word it knows ('the akita black bowl' -> 'the black bowl'): an unknown word right after 'the' and
    before a known content word; general rule over the training vocabulary (unknown nouns are kept)."""
    V = vocab(index)
    ws = normalise(instr).split()
    out = [w for i, w in enumerate(ws)
           if w in V or i == 0 or i + 1 >= len(ws) or ws[i - 1] != "the" or ws[i + 1] not in V or ws[i + 1] in STOP]
    return " ".join(out)


def cf_available() -> set:
    """Trained tasks with recorded per-chunk agentview frames (library/references/reach_frames*.npz)."""
    out = set()
    for f in sorted((ROOT / "tools" / "perception" / "assets" / "references").glob("reach_frames*.npz")):
        out |= set(np.load(f).files)
    return out


def cf_candidates(instr: str, key: np.ndarray | None, index: "SkillIndex") -> list[dict]:
    """COUNTERFACTUAL-LAYOUT candidates (E101): for each in-scene trained skill with recorded frames, except the layout the
    scene itself matches best, the plan 'that skill's wording + its layout's frames for the first 6 chunks' (the reach goes
    where that layout's trained object was; the real scene takes over for the grasp and the place)."""
    if key is None:
        return []
    sims = index.scene_sim(key)
    own = int(np.argmax(sims))
    have = cf_available()
    out = []
    for i in range(len(index.instr)):
        name = index.name[i].replace(":", "__")
        if sims[i] < SAME_SCENE or name not in have:   # own layout kept: pixel keys do not single it out (0.98 ties)
            continue
        c = coverage(instr, index.instr[i])
        out.append({"plan": [{"instr": index.instr[i], "cf": name, "cf_k": 6}], "score": round(0.5 * c, 3),
                    "why": f"counterfactual layout {index.name[i]} sim {sims[i]:.2f} cov {c:.2f}"})
    out.sort(key=lambda o: -o["score"])
    return out
