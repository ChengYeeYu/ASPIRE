"""Canonical rewrite of a paraphrased instruction into the trained dialect (entry program for *_lan suites).

Flattened from the canon_v12 -> v14 -> v15 -> v16 chain (old versions: experiments/2026-10-26_s1_language-and-swap/programs/).
Steps, all general rules, twin task excluded from the dialect:
  1. canon.normalize: general English normalisation (politeness, wishes, declaratives, separable particles)      (v14)
  2. canon.canonical: noisy-channel rewrite, Llama-2-7B equivalence + 4 x unseen-n-gram prior                       (v7)
  3. frame-fill fallback when a verb slot still holds a word the dialect never uses as a verb or as a noun            (v12, v15)
  4. dialect noun-phrase completion: left modifiers ('black' bowl) and right phrases ('drawer' of the cabinet)        (v13/v14)
  5. coordination article: 'the A and B' -> 'the A and the B'                                                        (v15)
  6. deletion rule: 'on top of the X' -> 'on the X' when 'top of the X' is out of dialect and 'on the X' is in it     (v16)
Evidence: experiments/2026-10-26_s1_language-and-swap/README.md. Precompute the Llama scores first:
tools/language/precompute_canon.py <suite>."""
from tools.language import canon

DESCRIPTION = "canon rewrite: normalise -> noisy-channel rewrite -> frame-fill fallback -> dialect completions -> deletion rule"


def twin(suite, task_id):
    """The trained task that a perturbed task comes from (excluded from the dialect)."""
    for suffix in ("_lan", "_swap", "_object", "_task", "_env"):
        if suite.endswith(suffix):
            return suite[: -len(suffix)], task_id
    return suite, task_id


def complete(sentence, exclude):
    """Insert the dialect's noun-phrase completions (two passes: right completions can add nouns that need a left one)."""
    d = canon.Dialect(exclude)
    ds = canon.Dialect(exclude)
    ds.sents = [w for (s, i), w in zip(canon._suite_index(exclude), ds.sents) if s == exclude[0]]
    left, _ = canon.completions(ds, min_frac=0.9, min_count=1)
    _, right = canon.completions(d)
    multi = {w for a, b in canon.MULTIWORD for w in a + b}
    right = {w: ph for w, ph in right.items() if w not in multi}
    ws = sentence.split()
    out = []
    for i, w in enumerate(ws):
        if w in left and (not out or out[-1] in ("the", "a", "both")):          # only bare nouns (no modifier yet)
            out.append(left[w])
        out.append(w)
        if w in right and tuple(ws[i + 1:i + 1 + len(right[w])]) != right[w] and (i + 1 >= len(ws) or ws[i + 1] != "of"):
            out += list(right[w])
    ws, out = out, []
    for w in ws:
        if w in left and (not out or out[-1] in ("the", "a", "both")):
            out.append(left[w])
        out.append(w)
    return " ".join(out)


def delete_rule(sentence, exclude):
    """'on top of the X' -> 'on the X' if the 4-gram 'top of the X' is unseen in the dialect and 'on the X' is seen."""
    d = canon.Dialect(exclude)
    ws = sentence.split()
    out, i = [], 0
    while i < len(ws):
        if ws[i:i + 3] == ["on", "top", "of"] and i + 4 < len(ws) and ws[i + 3] == "the":
            noun = ws[i + 4]
            if not d.seen(["top", "of", "the", noun]) and d.seen(["on", "the", noun]):
                out.append("on")
                i += 3
                continue
        out.append(ws[i])
        i += 1
    return " ".join(out)


def rewrite(instruction, exclude, log=lambda k, v: None):
    canon.SCORER["name"] = "NousResearch/Llama-2-7b-hf"
    canon.PRIOR["kind"] = "unseen234"
    canon.MULTI.update(on=True, compound=True)
    x = canon.normalize(instruction)
    r = canon.canonical(x, exclude=exclude, w=4.0, version="v3")
    d = canon.Dialect(exclude)
    verbs = {p[0] for p in canon.dialect_verbs(d)}
    nouns = {s[i + 1] for s in d.sents for i in range(len(s) - 1) if s[i] == "the"}
    ws = r.split()
    if any(ws[i] not in verbs and ws[i] not in nouns for i in canon.verb_slots(ws)):
        fills = [c for s, c in canon.frame_fill(x, exclude=exclude, extra=[], top=1, suite_completions=True, prior_w=4.0)]
        if fills:
            log("fallback", {"canon": r, "frame_fill": fills[0]})
            r = fills[0]
    r = complete(r, exclude)
    r = canon.coord_article(r, exclude)
    return delete_rule(r, exclude)


def setup(ctx):
    ex = twin(ctx.task.suite, ctx.task.task_id)
    ctx.instruction = rewrite(ctx.task.instruction, ex, ctx.log)
    ctx.log("instruction", ctx.instruction)
