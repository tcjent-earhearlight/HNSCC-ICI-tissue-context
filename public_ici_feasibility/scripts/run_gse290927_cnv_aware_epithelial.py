#!/usr/bin/env python3
"""CNV-aware epithelial classification for paired LSCC/adjacent GSE290927 samples."""

from __future__ import annotations

import gzip
import re
from pathlib import Path

import anndata as ad
import infercnvpy as cnv
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import sparse, stats


ROOT = Path(__file__).resolve().parents[1]
ADATA = ROOT / "data/GSE290927/GSE290927_LSCC_LSCCP_annotated_refined_log1p.h5ad"
GTF = ROOT / "data/references/gencode.v44.basic.annotation.gtf.gz"
OUT = ROOT / "results/gse290927_cnv_aware"
FIG = ROOT / "figures_gse290927_cnv_aware"

COLORS = {
    "adjacent": "#7A8694",
    "lscc": "#3E70A6",
    "supported": "#C73E3A",
    "indeterminate": "#E0A13B",
}


def save_figure(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG / f"{stem}.png", dpi=350, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def style_axis(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)


def parse_gencode_gene_positions(path: Path) -> pd.DataFrame:
    rows: list[tuple[str, str, int, int]] = []
    gene_name_re = re.compile(r'gene_name "([^"]+)"')
    with gzip.open(path, "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 9 or fields[2] != "gene":
                continue
            chromosome = fields[0]
            if chromosome not in {f"chr{i}" for i in range(1, 23)} | {"chrX", "chrY"}:
                continue
            match = gene_name_re.search(fields[8])
            if match:
                rows.append((match.group(1), chromosome, int(fields[3]), int(fields[4])))
    positions = pd.DataFrame(rows, columns=["gene", "chromosome", "start", "end"])
    return positions.drop_duplicates("gene", keep="first").set_index("gene")


def row_mean_abs(matrix: sparse.spmatrix | np.ndarray) -> np.ndarray:
    if sparse.issparse(matrix):
        return np.asarray(abs(matrix).mean(axis=1)).ravel()
    return np.mean(np.abs(np.asarray(matrix)), axis=1)


def mean_profile(matrix: sparse.spmatrix | np.ndarray, mask: np.ndarray) -> np.ndarray:
    selected = matrix[mask, :]
    if sparse.issparse(selected):
        return np.asarray(selected.mean(axis=0)).ravel()
    return np.asarray(selected).mean(axis=0)


def paired_wilcoxon(frame: pd.DataFrame, left: str, right: str) -> tuple[int, float, float]:
    complete = frame[[left, right]].dropna()
    if len(complete) < 2 or np.allclose(complete[left], complete[right]):
        return len(complete), np.nan, np.nan
    stat, pvalue = stats.wilcoxon(complete[left], complete[right], alternative="two-sided")
    return len(complete), float(stat), float(pvalue)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper", font_scale=0.9)

    positions = parse_gencode_gene_positions(GTF)
    adata = ad.read_h5ad(ADATA)
    epithelial = adata[adata.obs["major_celltype"].astype(str).eq("Epithelial")].copy()
    epithelial.var = epithelial.var.join(positions, how="left")
    n_positioned = int(epithelial.var["chromosome"].notna().sum())

    cell_tables: list[pd.DataFrame] = []
    pair_tables: list[dict[str, float | int | str]] = []
    chromosome_profiles: list[pd.Series] = []

    for pair_id in sorted(epithelial.obs["pair_id"].astype(int).unique()):
        pair = epithelial[epithelial.obs["pair_id"].astype(int).eq(pair_id)].copy()
        pair.obs["cnv_reference"] = np.where(
            pair.obs["group"].astype(str).eq("LSCCP"), "paired_adjacent_reference", "LSCC_query"
        )
        cnv.tl.infercnv(
            pair,
            reference_key="cnv_reference",
            reference_cat="paired_adjacent_reference",
            window_size=100,
            step=10,
            dynamic_threshold=1.5,
            chunksize=1000,
            n_jobs=1,
            key_added="cnv",
        )
        matrix = pair.obsm["X_cnv"]
        pair.obs["cnv_burden"] = row_mean_abs(matrix)
        is_adjacent = pair.obs["group"].astype(str).eq("LSCCP").to_numpy()
        is_lscc = ~is_adjacent
        threshold = float(np.quantile(pair.obs.loc[is_adjacent, "cnv_burden"], 0.95))
        pair.obs["cnv_status"] = "Paired adjacent reference"
        pair.obs.loc[is_lscc, "cnv_status"] = "CNV-indeterminate tumour-derived epithelial"
        pair.obs.loc[
            is_lscc & pair.obs["cnv_burden"].gt(threshold).to_numpy(), "cnv_status"
        ] = "CNV-supported malignant epithelial"

        keep = [
            "sample", "group", "pair_id", "leiden", "refined_celltype", "epithelial_origin",
            "score_ifn_mhcii", "score_mhcii_core", "cnv_burden", "cnv_status",
        ]
        table = pair.obs[keep].copy().reset_index(names="cell_barcode")
        cell_tables.append(table)

        supported = pair.obs["cnv_status"].eq("CNV-supported malignant epithelial").to_numpy()
        indeterminate = pair.obs["cnv_status"].eq("CNV-indeterminate tumour-derived epithelial").to_numpy()
        pair_tables.append(
            {
                "pair_id": pair_id,
                "n_lscc_epithelial": int(is_lscc.sum()),
                "n_adjacent_epithelial": int(is_adjacent.sum()),
                "n_cnv_supported": int(supported.sum()),
                "cnv_supported_fraction": float(supported.sum() / is_lscc.sum()),
                "adjacent_cnv_95pct_threshold": threshold,
                "median_cnv_adjacent": float(pair.obs.loc[is_adjacent, "cnv_burden"].median()),
                "median_cnv_lscc": float(pair.obs.loc[is_lscc, "cnv_burden"].median()),
                "median_ifn_adjacent": float(pair.obs.loc[is_adjacent, "score_ifn_mhcii"].median()),
                "median_ifn_lscc_all": float(pair.obs.loc[is_lscc, "score_ifn_mhcii"].median()),
                "median_ifn_cnv_supported": (
                    float(pair.obs.loc[supported, "score_ifn_mhcii"].median()) if supported.any() else np.nan
                ),
                "median_ifn_cnv_indeterminate": (
                    float(pair.obs.loc[indeterminate, "score_ifn_mhcii"].median()) if indeterminate.any() else np.nan
                ),
            }
        )

        chr_pos = pair.uns["cnv"]["chr_pos"]
        lscc_profile = mean_profile(matrix, is_lscc)
        profile = {}
        ordered = list(chr_pos.keys())
        for idx, chromosome in enumerate(ordered):
            start = int(chr_pos[chromosome])
            stop = int(chr_pos[ordered[idx + 1]]) if idx + 1 < len(ordered) else matrix.shape[1]
            profile[chromosome] = float(np.mean(np.abs(lscc_profile[start:stop])))
        chromosome_profiles.append(pd.Series(profile, name=str(pair_id)))

    cells = pd.concat(cell_tables, ignore_index=True)
    pairs = pd.DataFrame(pair_tables).sort_values("pair_id")
    chromosomes = pd.DataFrame(chromosome_profiles)
    chromosomes.index.name = "pair_id"
    chromosomes = chromosomes.reindex(columns=[f"chr{i}" for i in range(1, 23)])

    cells.to_csv(OUT / "S01_epithelial_cell_cnv_status.csv.gz", index=False, compression="gzip")
    pairs.to_csv(OUT / "S02_pair_cnv_and_ifn_summary.csv", index=False)
    chromosomes.to_csv(OUT / "S03_pair_chromosome_cnv_burden.csv")

    tests = []
    for label, left, right in [
        ("CNV burden: LSCC vs paired adjacent", "median_cnv_lscc", "median_cnv_adjacent"),
        ("IFN/MHC-II: all LSCC epithelial vs paired adjacent", "median_ifn_lscc_all", "median_ifn_adjacent"),
        ("IFN/MHC-II: CNV-supported LSCC vs paired adjacent", "median_ifn_cnv_supported", "median_ifn_adjacent"),
        ("IFN/MHC-II: CNV-supported vs CNV-indeterminate within LSCC", "median_ifn_cnv_supported", "median_ifn_cnv_indeterminate"),
    ]:
        n, statistic, pvalue = paired_wilcoxon(pairs, left, right)
        tests.append({"comparison": label, "n_pairs": n, "wilcoxon_statistic": statistic, "pvalue": pvalue})
    tests_frame = pd.DataFrame(tests)
    tests_frame.to_csv(OUT / "S04_paired_wilcoxon_tests.csv", index=False)

    fig, ax = plt.subplots(figsize=(3.4, 3.1))
    for _, row in pairs.iterrows():
        ax.plot([0, 1], [row["median_cnv_adjacent"], row["median_cnv_lscc"]], color="#B4BAC1", lw=0.8)
        ax.scatter(0, row["median_cnv_adjacent"], color=COLORS["adjacent"], s=24, zorder=3)
        ax.scatter(1, row["median_cnv_lscc"], color=COLORS["lscc"], s=24, zorder=3)
    p_cnv = tests_frame.loc[tests_frame["comparison"].str.startswith("CNV burden"), "pvalue"].iloc[0]
    ax.set_xticks([0, 1], ["Paired adjacent", "LSCC"])
    ax.set_ylabel("Median expression-inferred CNV burden", fontsize=8)
    ax.set_title(f"Paired epithelial CNV burden\nWilcoxon P={p_cnv:.3g}", fontsize=9)
    style_axis(ax)
    save_figure(fig, "P13_GSE290927_paired_epithelial_CNV_burden")

    fig, ax = plt.subplots(figsize=(4.2, 3.1))
    ax.bar(pairs["pair_id"].astype(str), pairs["cnv_supported_fraction"], color=COLORS["supported"])
    ax.set_ylim(0, 1)
    ax.set_xlabel("LSCC pair", fontsize=8)
    ax.set_ylabel("CNV-supported fraction", fontsize=8)
    ax.set_title("CNV-supported malignant epithelial fraction", fontsize=9)
    style_axis(ax)
    save_figure(fig, "P14_GSE290927_CNV_supported_fraction")

    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    x_positions = [0, 1, 2]
    columns = ["median_ifn_adjacent", "median_ifn_lscc_all", "median_ifn_cnv_supported"]
    colors = [COLORS["adjacent"], COLORS["lscc"], COLORS["supported"]]
    for _, row in pairs.iterrows():
        values = [row[column] for column in columns]
        ax.plot(x_positions, values, color="#C2C7CC", lw=0.7, zorder=1)
        for x, value, color in zip(x_positions, values, colors, strict=True):
            if pd.notna(value):
                ax.scatter(x, value, color=color, s=22, zorder=2)
    p_supported = tests_frame.loc[
        tests_frame["comparison"].eq("IFN/MHC-II: CNV-supported LSCC vs paired adjacent"), "pvalue"
    ].iloc[0]
    ax.set_xticks(x_positions, ["Adjacent", "All LSCC epi", "CNV-supported"])
    ax.set_ylabel("Median IFN/MHC-II score", fontsize=8)
    ax.set_title(f"Malignant epithelial IFN/MHC-II\nCNV-supported vs adjacent P={p_supported:.3g}", fontsize=9)
    style_axis(ax)
    save_figure(fig, "P15_GSE290927_CNV_supported_IFN_MHCII")

    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    sns.heatmap(chromosomes, cmap="mako", linewidths=0.25, linecolor="white", ax=ax, cbar_kws={"label": "Mean |CNV|"})
    ax.set_xlabel("Chromosome", fontsize=8)
    ax.set_ylabel("LSCC pair", fontsize=8)
    ax.set_title("Chromosome-level epithelial CNV burden", fontsize=9)
    ax.tick_params(labelsize=7)
    save_figure(fig, "P16_GSE290927_chromosome_CNV_heatmap")

    summary = [
        "# GSE290927 CNV-aware epithelial classification",
        "",
        f"- Epithelial cells: {len(epithelial):,}; genes with GENCODE positions: {n_positioned:,}/{epithelial.n_vars:,}.",
        "- infercnvpy v0.6.1 was run independently for each of 10 LSCC/adjacent pairs using paired adjacent epithelial cells as the reference.",
        "- The fixed CNV-supported threshold was the pair-specific 95th percentile of adjacent epithelial CNV burden.",
        "- CNV-negative LSCC epithelial cells are labelled CNV-indeterminate, not benign.",
        f"- Total CNV-supported LSCC epithelial cells: {int(pairs['n_cnv_supported'].sum()):,}/{int(pairs['n_lscc_epithelial'].sum()):,} ({pairs['n_cnv_supported'].sum()/pairs['n_lscc_epithelial'].sum():.1%}).",
        "",
        "## Paired tests",
        "",
    ]
    for row in tests:
        summary.append(f"- {row['comparison']}: n={row['n_pairs']}, Wilcoxon P={row['pvalue']:.4g}.")
    summary.extend(
        [
            "",
            "## Interpretation guardrail",
            "",
            "- Expression-inferred CNV supports malignant identity but is not a substitute for DNA copy-number profiling.",
            "- The CNV threshold and the pre-existing IFN/MHC-II signature were not tuned against these results.",
        ]
    )
    (OUT / "gse290927_cnv_aware_summary.md").write_text("\n".join(summary), encoding="utf-8")


if __name__ == "__main__":
    main()
