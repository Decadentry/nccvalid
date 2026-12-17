"""E1b: null studies as in E1 but the final model keeps at most 3 features (the number the
source paper carried into its final model), chosen by stability frequency.

Apparent, grouped 5-fold CV and external AUCs only (no bootstrap).
Writes results/e1b_null_top3.json.
"""

from __future__ import annotations

import json
from multiprocessing import Pool

import run_simulations as rs

from nccvalid import PipelineConfig, SimConfig

rs.CFG = PipelineConfig(stability_boot=30, max_selected=3)


def main() -> None:
    null = SimConfig()
    with Pool(2) as pool:
        rows = rs.run([(null, 5000 + s, False, True) for s in range(120)], pool, "e1b")
    (rs.OUT / "e1b_null_top3.json").write_text(json.dumps(
        {"config": null.__dict__, "pipeline": rs.CFG.__dict__, "summary": rs.summarise(rows),
         "studies": rows}, indent=1))
    print(json.dumps(rs.summarise(rows), indent=1)[:2000])


if __name__ == "__main__":
    main()
