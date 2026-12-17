"""Figures from results/*.json (no new computation)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "docs" / "figures"


def fig_null() -> None:
    e1 = json.loads((RES / "e1_null.json").read_text())["studies"]
    blocks = [("apparent", "Apparent\n(same data)"), ("boot_corrected", "Bootstrap\ncorrected"),
              ("cv", "Grouped\n5-fold CV"), ("external", "External\n(4,000 new sets)")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, key, title in [(axes[0], "auc_full", "AUC of base + selected features"),
                           (axes[1], "dauc", "Gain in AUC over the base model")]:
        data = [[r[b][key] for r in e1 if b in r] for b, _ in blocks]
        ax.boxplot(data, widths=0.55, showfliers=False)
        for i, d in enumerate(data, 1):
            ax.scatter(np.random.default_rng(i).normal(i, 0.06, len(d)), d, s=5, alpha=0.35,
                       color="#0E7C86")
        ax.set_xticks(range(1, 5), [lab for _, lab in blocks], fontsize=9)
        ax.set_title(title, fontsize=11)
        if key == "dauc":
            ax.axhline(0, color="grey", lw=0.8, ls="--")
    fig.suptitle(f"E1: {len(e1)} simulated null studies (82 matched pairs, 408 features, "
                 "none real)", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "e1_null_auc.png", dpi=150)
    plt.close(fig)


def fig_lag() -> None:
    e4 = json.loads((RES / "e4_lag.json").read_text())
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for key, lab, col in [("large_marker", "marker (tau 3 y)", "#0E7C86"),
                          ("large_feature", "feature (tau 2 y)", "#C2410C")]:
        rows = [r for r in e4[key] if r["mauc"] is not None]
        x = np.arange(len(rows))
        y = [r["mauc"] for r in rows]
        lo = [r["mauc"] - r["ci"][0] for r in rows]
        hi = [r["ci"][1] - r["mauc"] for r in rows]
        ax.errorbar(x, y, yerr=[lo, hi], marker="o", capsize=3, label=lab, color=col)
        ax.set_xticks(x, [f"{r['lag_lo']}-{r['lag_hi']}" for r in rows])
    ax.axhline(0.5, color="grey", lw=0.8, ls="--")
    ax.set_xlabel("Years from sample to diagnosis (case)")
    ax.set_ylabel("Matched AUC (95% CI)")
    ax.set_title("E4: lag-time-stratified matched AUC (simulated, 4,000 sets)", fontsize=10)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "e4_lag.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    fig_null()
    fig_lag()
    print("figures written to", FIG)
