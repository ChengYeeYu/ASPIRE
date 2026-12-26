"""The library copy of a reworded-instruction session must not tell the task's own trained wording, not even through near-copies.
python tests/test_masking.py"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import session  # noqa: E402

lib = Path(tempfile.mkdtemp())
a = lib / "tools" / "language" / "assets"
a.mkdir(parents=True)
own, other = "put the bowl in the drawer of the cabinet and close it", "open the top drawer"
(a / "trained_instructions.json").write_text(json.dumps({"libero_10": ["x", other, "y", own]}))
near = own.replace("close", "shut")
(a / "canon_cache.json").write_text(json.dumps({json.dumps(["v3", near, ["libero_10", 3], 2.0]): near, json.dumps(["v3", other, ["libero_10", 1], 2.0]): other,
                                                json.dumps(["v3", other, ["libero_10", 30], 2.0]): "kept"}))
(a / "canon_devset.json").write_text(json.dumps([[near, "libero_10", 3], [other, "libero_10", 1]]))
(lib / "notes.md").write_text(f"example: {own}\n")
assert session.hide_original_wording(lib, "libero_10_swap", 3) == 0
session.hide_original_wording(lib, "libero_10_lan", 3)
text = "".join(p.read_text() for p in session.files(lib))
assert "bowl in the drawer" not in text and text.count(other) >= 4 and "kept" in text
t = json.loads((a / "trained_instructions.json").read_text())["libero_10"]
assert len(t) == 4 and t[3] == "hidden" and t[1] == other                 # the ids of the other tasks stay the same
assert len(json.loads((a / "canon_devset.json").read_text())) == 1 and len(json.loads((a / "canon_cache.json").read_text())) == 2
print("masking ok")
