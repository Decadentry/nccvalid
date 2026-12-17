"""Monte Carlo standard errors of the E1 means (sd / sqrt(n)); writes results/e1_mcse.json."""

import json
import math
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "results"
s = json.loads((RES / "e1_null.json").read_text())["summary"]
out = {f"{b}.{k}": s[f"{b}.{k}"]["sd"] / math.sqrt(s[f"{b}.{k}"]["n"])
       for b in ("apparent", "boot_corrected", "cv", "external") for k in ("auc_full", "dauc")}
(RES / "e1_mcse.json").write_text(json.dumps(out, indent=1))
print(out)
