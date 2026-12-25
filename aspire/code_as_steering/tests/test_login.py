"""A login that Claude has blanked must never replace a good one.   python tests/test_login.py"""
import sys, json, os, tempfile, time; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts")); import common
d=Path(tempfile.mkdtemp()); real=d/"real.json"; c=d/"c"; c.mkdir(); mine=c/".credentials.json"; common.REAL_CREDENTIALS=real
w=lambda p,t,e,age: (p.write_text(json.dumps({"claudeAiOauth":{"accessToken":t,"expiresAt":e}})), os.utime(p,(time.time()-age,)*2))
g=lambda p: json.loads(p.read_text())["claudeAiOauth"]["accessToken"]
w(real,"good",5,100); w(mine,"",0,0); common.sync_credentials(c); assert g(real)==g(mine)=="good"
w(mine,"refreshed",9,0); common.sync_credentials(c); assert g(real)=="refreshed"
w(real,"",0,0); w(mine,"ok",9,50); common.sync_credentials(c); assert g(real)=="ok"
mine.unlink(); common.sync_credentials(c); assert g(mine)=="ok"; print("login sync ok")
