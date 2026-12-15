"""compose_lan_bank with the consolidated bank (BANK=place_bank8): paraphrase x swapped layout, canon_v16 + place_bank8. Wrapper."""
import os
from pathlib import Path
os.environ["BANK"] = "place_bank8"
exec(compile((Path(__file__).parent / "compose_lan_bank.py").read_text(), str(Path(__file__).parent / "compose_lan_bank.py"), "exec"))
