#!/usr/bin/env python3
"""Predefined threshold and leave-one-pair-out sensitivity checks for LSCC CNV calls."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/gse290927_cnv_aware"
CELLS = OUT / "S01_epithelial_cell_cnv_status.csv.gz"


def paired_p(frame: pd.DataFrame, left: str, right: str) -> float:
    complete = frame[[left, right]].dropna()
    if len(complete) < 2 or np.allclose(complete[left], complete[right]):
        return np.nan
    return float(stats.wilcoxon(complete[left], complete[right], alternative="two-sided").pvalue)


def main() -> None:
    cells = pd.read_csv(CELLS)
    pair_rows = []
    threshold_rows = []

    for quantile in (0.90, 0.95, 0.99):
        current = []
        for pair_id, group in cells.groupby("pair_id"):
            adjacent = group[group["group"].eq("LSCCP")]
            lscc = group[group["group"].eq("LSCC")]
            threshold = float(adjacent["cnv_burden"].quantile(quantile))
            supported = lscc[lscc["cnv_burden"].gt(threshold)]
            rho, rho_p = stats.spearmanr(lscc["cnv_burden"], lscc["score_ifn_mhcii"])
            row = {
                "threshold_quantile": quantile,
                "pair_id": pair_id,
                "n_lscc": len(lscc),
                "n_supported": len(supported),
                "supported_fraction": len(supported) / len(lscc),
                "median_ifn_adjacent": float(adjacent["score_ifn_mhcii"].median()),
                "median_ifn_lscc_all": float(lscc["score_ifn_mhcii"].median()),
                "median_ifn_supported": float(supported["score_ifn_mhcii"].median()) if len(supported) else np.nan,
                "cell_level_cnv_ifn_spearman_r": float(rho),
                "cell_level_cnv_ifn_spearman_p": float(rho_p),
            }
            pair_rows.append(row)
            current.append(row)
        frame = pd.DataFrame(current)
        threshold_rows.append(
            {
                "threshold_quantile": quantile,
                "median_supported_fraction_across_pairs": float(frame["supported_fraction"].median()),
                "weighted_supported_fraction": float(frame["n_supported"].sum() / frame["n_lscc"].sum()),
                "ifn_supported_vs_adjacent_wilcoxon_p": paired_p(
                    frame, "median_ifn_supported", "median_ifn_adjacent"
                ),
                "median_within_pair_cnv_ifn_spearman_r": float(
                    frame["cell_level_cnv_ifn_spearman_r"].median()
                ),
            }
        )

    pair_frame = pd.DataFrame(pair_rows)
    threshold_frame = pd.DataFrame(threshold_rows)
    pair_frame.to_csv(OUT / "S05_cnv_threshold_sensitivity_by_pair.csv", index=False)
    threshold_frame.to_csv(OUT / "S06_cnv_threshold_sensitivity_summary.csv", index=False)

    primary = pair_frame[pair_frame["threshold_quantile"].eq(0.95)].copy()
    loo_rows = []
    for omitted_pair in sorted(primary["pair_id"].unique()):
        keep = primary[primary["pair_id"].ne(omitted_pair)]
        loo_rows.append(
            {
                "omitted_pair": omitted_pair,
                "n_pairs": len(keep),
                "all_lscc_vs_adjacent_ifn_p": paired_p(keep, "median_ifn_lscc_all", "median_ifn_adjacent"),
                "cnv_supported_vs_adjacent_ifn_p": paired_p(
                    keep, "median_ifn_supported", "median_ifn_adjacent"
                ),
            }
        )
    loo = pd.DataFrame(loo_rows)
    loo.to_csv(OUT / "S07_leave_one_pair_out_ifn_sensitivity.csv", index=False)

    lines = [
        "# GSE290927 CNV sensitivity QA",
        "",
        "The 95th-percentile paired-adjacent threshold remains the locked primary definition. The 90th and 99th percentiles are sensitivity analyses only.",
        "",
    ]
    for row in threshold_rows:
        lines.append(
            "- Adjacent quantile {threshold_quantile:.0%}: weighted CNV-supported fraction={weighted_supported_fraction:.1%}; "
            "CNV-supported IFN/MHC-II vs adjacent P={ifn_supported_vs_adjacent_wilcoxon_p:.4g}; "
            "median within-pair CNV/IFN Spearman r={median_within_pair_cnv_ifn_spearman_r:.3f}.".format(**row)
        )
    lines.extend(
        [
            "",
            f"- Leave-one-pair-out all-LSCC epithelial IFN/MHC-II P-value range: {loo['all_lscc_vs_adjacent_ifn_p'].min():.4g} to {loo['all_lscc_vs_adjacent_ifn_p'].max():.4g}.",
            f"- Leave-one-pair-out CNV-supported IFN/MHC-II P-value range: {loo['cnv_supported_vs_adjacent_ifn_p'].min():.4g} to {loo['cnv_supported_vs_adjacent_ifn_p'].max():.4g}.",
            "- No threshold in the predefined sensitivity set is used to replace the locked 95th-percentile primary call.",
        ]
    )
    (OUT / "gse290927_cnv_sensitivity_summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
