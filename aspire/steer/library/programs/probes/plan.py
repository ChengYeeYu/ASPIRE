"""Probe: run a skill plan given as JSON in $PLAN (list of steps, see tools/retrieval/seqprog.py), or several plans
($PLANS = JSON list of plans, episode i -> plan i mod n). $ADAPTERS: JSON list (one adapter path or null per plan)."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.retrieval import seqprog  # noqa: E402

DESCRIPTION = "skill plan probe"
N_ACTION_STEPS = 10
_AD = json.loads(os.environ["ADAPTERS"]) if os.environ.get("ADAPTERS") else None
if os.environ.get("PLANS"):
    globals().update(seqprog.make_mux(json.loads(os.environ["PLANS"]), _AD))
else:
    globals().update(seqprog.make(json.loads(os.environ["PLAN"]), _AD[0] if _AD else None))
