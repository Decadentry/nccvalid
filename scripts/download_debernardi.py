"""Download S1 Data of Debernardi et al. PLoS Med 2020 (doi:10.1371/journal.pmed.1003489).

Licence: CC BY 4.0 (PLOS). Cite the article when you use the data. The file is saved to
data/debernardi_s1.xlsx and is not part of this repository.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nccvalid.data import S1_SHA256, S1_URL  # noqa: E402


def main(out: str = "data/debernardi_s1.xlsx") -> int:
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        print(f"downloading {S1_URL}")
        with urllib.request.urlopen(S1_URL, timeout=60) as r:  # noqa: S310
            path.write_bytes(r.read())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != S1_SHA256:
        print(f"WARNING: sha256 {digest} differs from the expected {S1_SHA256}")
        return 1
    print(f"ok: {path} (sha256 verified). Licence CC BY 4.0, Debernardi et al. PLoS Med 2020.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
