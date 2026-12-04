#!/usr/bin/env python3
"""Full LSCC/adjacent single-cell annotation and fixed-signature transfer for GSE290927."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY_DEPS = ROOT / "python_sc"
if PY_DEPS.exists():
    sys.path.insert(0, str(PY_DEPS))

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / ".numba_cache"))

import anndata as ad
import harmonypy as hm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scanpy.external as sce
import seaborn as sns
from scipy import sparse, stats


SOURCE = Path(
    "/path/to/local_resource"
    "outputs/GSE290927_40样本原始数据整理"
)
OUT = ROOT / "results" / "gse290927_lscc_full"
TABLES = ROOT / "figure_source_tables" / "gse290927_lscc_full"
FIGURES = ROOT / "figures_gse290927_step4"
DATA_OUT = ROOT / "data" / "GSE290927"
for path in (OUT, TABLES, FIGURES, DATA_OUT, ROOT / ".mplconfig", ROOT / ".numba_cache"):
    path.mkdir(parents=True, exist_ok=True)

SEED = 20260801
np.random.seed(SEED)
sc.settings.verbosity = 2

COLORS = {
    "ink": "#24313F",
    "muted": "#6E7781",
    "grid": "#D9DEE7",
    "blue": "#2F6F9F",
    "blue_light": "#DCEAF3",
    "orange": "#D98C30",
    "orange_light": "#F4E2C7",
    "rose": "#B95C70",
    "olive": "#6F8F4E",
    "neutral": "#8D99A6",
}

MAJOR_MARKERS = {
    "Epithelial": ["EPCAM", "KRT5", "KRT14", "KRT17", "KRT19", "KRT8", "KRT18", "TP63", "SFN"],
    "T cell": ["CD3D", "CD3E", "CD3G", "TRAC", "TRBC1", "IL7R", "LTB"],
    "NK cell": ["NKG7", "GNLY", "KLRD1", "KLRB1", "FCGR3A", "TRDC"],
    "B cell": ["MS4A1", "CD79A", "CD79B", "CD37", "CD22", "CD19", "CD74"],
    "Plasma cell": ["MZB1", "JCHAIN", "SDC1", "DERL3", "IGHG1", "IGKC"],
    "Myeloid": ["LYZ", "LST1", "TYROBP", "FCER1G", "AIF1", "CTSS", "CST3"],
    "Fibroblast": ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "COL6A1", "PDGFRA"],
    "Endothelial": ["PECAM1", "VWF", "EMCN", "KDR", "ENG", "RAMP2", "PLVAP"],
    "Pericyte": ["RGS5", "CSPG4", "MCAM", "RBP1", "ACTA2", "TAGLN", "NOTCH3"],
    "Mast cell": ["TPSAB1", "TPSB2", "KIT", "CPA3", "MS4A2", "HPGDS"],
}

FIXED_SIGNATURES = {
    "ifn_mhcii": [
        "HLA-DRA", "HLA-DRB1", "HLA-DPA1", "HLA-DPB1", "HLA-DQA1", "HLA-DQB1",
        "CD74", "STAT1", "IRF1", "IFI27", "IFITM1", "CXCL10", "CIITA",
    ],
    "mhcii_core": ["HLA-DRA", "HLA-DRB1", "HLA-DPA1", "HLA-DPB1", "CD74", "CIITA"],
    "cytotoxic": ["CD8A", "CD8B", "GZMB", "GZMA", "PRF1", "NKG7", "GNLY", "IFNG"],
    "ecm_broad": ["COL1A1", "COL1A2", "COL3A1", "FN1", "POSTN", "ACTA2", "TAGLN", "DCN", "LUM"],
    "ecm_compact": ["COL17A1", "MMP1", "TTN", "GPNMB"],
}

SUBTYPE_MARKERS = {
    "CD8_effector": ["CD8A", "CD8B", "CCL5", "GZMK", "GZMH", "NKG7", "PRF1"],
    "T_exhausted": ["PDCD1", "HAVCR2", "LAG3", "TIGIT", "TOX", "CXCL13"],
    "Treg": ["FOXP3", "IL2RA", "CTLA4", "IKZF2", "TNFRSF18"],
    "T_memory": ["IL7R", "LTB", "MALAT1", "CCR7", "TCF7", "LTST1"],
    "Macrophage": ["C1QA", "C1QB", "C1QC", "APOE", "CD68", "MSR1"],
    "Monocyte": ["S100A8", "S100A9", "FCN1", "VCAN", "CTSS", "LILRB1"],
    "Dendritic": ["FCER1A", "CD1C", "CLEC10A", "CST3", "HLA-DQA1"],
    "Neutrophil": ["FCGR3B", "CSF3R", "CXCR2", "FPR1", "S100A8", "S100A9"],
    "CAF_POSTN": ["POSTN", "COL1A1", "COL1A2", "COL3A1", "THY1", "FAP"],
    "CAF_inflammatory": ["CXCL12", "CXCL14", "CFD", "C7", "IL6", "CCL2"],
    "Epithelial_pEMT": ["LAMC2", "VIM", "ITGA5", "TGFBI", "PDPN", "SERPINE1"],
    "Epithelial_IFN_MHCII": FIXED_SIGNATURES["ifn_mhcii"],
    "Epithelial_cycling": ["MKI67", "TOP2A", "UBE2C", "CENPF", "TYMS"],
}

# Cluster-level corrections based on the ranked marker table. These overrides
# are intentionally conservative and remove APC/myeloid contamination from the
# T/NK lineage used in the transfer analysis.
MANUAL_CLUSTER_OVERRIDES = {
    "1": ("Myeloid", "CXCL8/S100A8/S100A9/AQP9 myeloid-neutrophil program"),
    "11": ("Myeloid", "C1QA/C1QB/C1QC/TYROBP macrophage program"),
    "12": ("Myeloid", "FCER1G/TYROBP/CD14/MS4A7 myeloid program"),
    "14": ("Doublet", "Immunoglobulin/MZB1 mixed with C1Q/IL1B myeloid markers"),
    "20": ("Myeloid", "HLA-II/CD83/CD86/TYROBP antigen-presenting myeloid program"),
    "23": ("Epithelial", "LAMC2/LAMA3/LAMB3/COL17A1/KRT17 epithelial program"),
    "24": ("Doublet", "Immunoglobulin/JCHAIN mixed with MMP12/S100A8/S100A9"),
    "25": ("Doublet", "Immunoglobulin mixed with COL1A1/COL1A2/ACTA2/POSTN"),
    "31": ("B cell", "BANK1/MS4A1/CD37/CD79A B-cell program"),
}


def direct_score(adata: ad.AnnData, genes: list[str]) -> tuple[np.ndarray, list[str]]:
    present = [g for g in genes if g in adata.var_names]
    if not present:
        return np.full(adata.n_obs, np.nan), []
    block = adata[:, present].X
    values = np.asarray(block.mean(axis=1)).ravel() if sparse.issparse(block) else block.mean(axis=1)
    return values.astype(np.float32), present


def robust_z(values: pd.Series) -> pd.Series:
    med = values.median()
    mad = np.median(np.abs(values - med))
    if not np.isfinite(mad) or mad == 0:
        sd = values.std(ddof=1)
        return (values - values.mean()) / sd if np.isfinite(sd) and sd > 0 else values * 0
    return 0.6745 * (values - med) / mad


def bh_fdr(p_values: pd.Series) -> pd.Series:
    p = p_values.to_numpy(float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return pd.Series(out, index=p_values.index)
    order = np.argsort(p[ok])
    ranked = p[ok][order]
    adjusted = np.minimum.accumulate((ranked * len(ranked) / np.arange(1, len(ranked) + 1))[::-1])[::-1]
    adjusted = np.minimum(adjusted, 1.0)
    target = np.where(ok)[0][order]
    out[target] = adjusted
    return pd.Series(out, index=p_values.index)


def sample_meta(sample_dir: Path, group: str) -> dict[str, object]:
    sample = sample_dir.name.split("_", 1)[1]
    match = re.search(r"(\d+)$", sample)
    pair_id = int(match.group(1)) if match else np.nan
    return {"sample": sample, "group": group, "pair_id": pair_id, "gsm_stem": sample_dir.name}


def read_and_qc(sample_dir: Path, group: str) -> tuple[ad.AnnData, dict[str, object]]:
    meta = sample_meta(sample_dir, group)
    prefix = f"{sample_dir.name}_"
    a = sc.read_10x_mtx(sample_dir, var_names="gene_symbols", make_unique=True, prefix=prefix, cache=False)
    a.obs_names = [f"{meta['sample']}::{x}" for x in a.obs_names]
    for key, value in meta.items():
        a.obs[key] = value
    a.var["mt"] = a.var_names.str.upper().str.startswith("MT-")
    sc.pp.calculate_qc_metrics(a, qc_vars=["mt"], inplace=True, percent_top=None, log1p=False)

    n_raw = a.n_obs
    upper_genes = max(6000.0, float(np.quantile(a.obs["n_genes_by_counts"], 0.995)))
    upper_counts = max(40000.0, float(np.quantile(a.obs["total_counts"], 0.9975)))
    keep = (
        (a.obs["n_genes_by_counts"] >= 200)
        & (a.obs["n_genes_by_counts"] <= upper_genes)
        & (a.obs["total_counts"] >= 500)
        & (a.obs["total_counts"] <= upper_counts)
        & (a.obs["pct_counts_mt"] <= 25)
    )
    a = a[keep].copy()
    before_doublet = a.n_obs
    scrublet_ok = False
    try:
        sc.pp.scrublet(a, expected_doublet_rate=0.06, random_state=SEED)
        if "predicted_doublet" in a.obs:
            scrublet_ok = True
            a = a[~a.obs["predicted_doublet"].fillna(False)].copy()
    except Exception as exc:
        print(f"Scrublet warning for {meta['sample']}: {exc}", file=sys.stderr)
        a.obs["doublet_score"] = np.nan
        a.obs["predicted_doublet"] = False

    qc = {
        **meta,
        "raw_cells": n_raw,
        "post_basic_qc_cells": before_doublet,
        "post_doublet_qc_cells": a.n_obs,
        "basic_qc_retained_fraction": before_doublet / n_raw if n_raw else np.nan,
        "doublet_removed": before_doublet - a.n_obs,
        "scrublet_completed": scrublet_ok,
        "upper_genes_threshold": upper_genes,
        "upper_counts_threshold": upper_counts,
        "median_genes_post_qc": float(a.obs["n_genes_by_counts"].median()),
        "median_counts_post_qc": float(a.obs["total_counts"].median()),
        "median_mt_pct_post_qc": float(a.obs["pct_counts_mt"].median()),
    }
    return a, qc


def annotate_major_clusters(adata: ad.AnnData) -> tuple[pd.DataFrame, pd.DataFrame]:
    score_cols = []
    coverage_rows = []
    for label, genes in {**MAJOR_MARKERS, **FIXED_SIGNATURES, **SUBTYPE_MARKERS}.items():
        col = "score_" + re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_").lower()
        score, present = direct_score(adata, genes)
        adata.obs[col] = score
        score_cols.append((label, col))
        coverage_rows.append({
            "program": label,
            "program_class": "major_marker" if label in MAJOR_MARKERS else "fixed_signature" if label in FIXED_SIGNATURES else "subtype_marker",
            "n_defined": len(genes),
            "n_present": len(present),
            "present_genes": ";".join(present),
            "missing_genes": ";".join(sorted(set(genes) - set(present))),
        })

    major_cols = [(label, col) for label, col in score_cols if label in MAJOR_MARKERS]
    cluster_means = adata.obs.groupby("leiden", observed=True)[[x[1] for x in major_cols]].mean()
    cluster_z = cluster_means.apply(robust_z, axis=0)
    labels = []
    margins = []
    for cluster in cluster_z.index:
        row = cluster_z.loc[cluster]
        order = row.sort_values(ascending=False)
        top_col = order.index[0]
        top_label = dict((col, label) for label, col in major_cols)[top_col]
        margin = float(order.iloc[0] - order.iloc[1]) if len(order) > 1 else np.nan
        labels.append(top_label)
        margins.append(margin)
    cluster_annotation = pd.DataFrame({
        "leiden": cluster_z.index.astype(str),
        "auto_major_celltype": labels,
        "top_vs_second_z_margin": margins,
    })
    for label, col in major_cols:
        cluster_annotation[f"mean_{label}"] = cluster_means[col].to_numpy()
        cluster_annotation[f"z_{label}"] = cluster_z[col].to_numpy()

    cluster_annotation["major_celltype"] = cluster_annotation["auto_major_celltype"]
    cluster_annotation["annotation_basis"] = "automatic marker-score label"
    for cluster, (label, reason) in MANUAL_CLUSTER_OVERRIDES.items():
        mask = cluster_annotation["leiden"].eq(cluster)
        cluster_annotation.loc[mask, "major_celltype"] = label
        cluster_annotation.loc[mask, "annotation_basis"] = "manual marker QA: " + reason

    mapping = cluster_annotation.set_index("leiden")["major_celltype"].to_dict()
    adata.obs["major_celltype"] = adata.obs["leiden"].astype(str).map(mapping).astype("category")
    return cluster_annotation, pd.DataFrame(coverage_rows)


def make_marker_table(adata: ad.AnnData) -> pd.DataFrame:
    sc.tl.rank_genes_groups(adata, groupby="leiden", method="t-test_overestim_var", n_genes=20, use_raw=False)
    frame = sc.get.rank_genes_groups_df(adata, group=None)
    return frame.rename(columns={"group": "leiden"})


def sample_level_tables(adata: ad.AnnData) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    obs = adata.obs.copy()
    composition = (
        obs.groupby(["sample", "group", "pair_id", "major_celltype"], observed=True)
        .size().rename("n_cells").reset_index()
    )
    totals = composition.groupby("sample")["n_cells"].transform("sum")
    composition["fraction"] = composition["n_cells"] / totals

    fixed_cols = {name: f"score_{name}" for name in FIXED_SIGNATURES}
    lineage_masks = {
        "epithelial": obs["major_celltype"].eq("Epithelial"),
        "t_nk": obs["major_celltype"].isin(["T cell", "NK cell"]),
        "fibroblast": obs["major_celltype"].eq("Fibroblast"),
    }
    rows = []
    for lineage, mask in lineage_masks.items():
        sub = obs.loc[mask].copy()
        for sample, frame in sub.groupby("sample", observed=True):
            row = {
                "sample": sample,
                "group": frame["group"].iloc[0],
                "pair_id": int(frame["pair_id"].iloc[0]),
                "lineage": lineage,
                "n_cells": len(frame),
            }
            for name, col in fixed_cols.items():
                row[name] = float(frame[col].mean())
                threshold = float(obs.loc[mask, col].quantile(0.75))
                row[f"{name}_high_fraction"] = float((frame[col] >= threshold).mean())
            rows.append(row)
    lineage = pd.DataFrame(rows)

    wide_parts = []
    for lineage_name in lineage["lineage"].unique():
        z = lineage[lineage["lineage"] == lineage_name].copy()
        rename = {c: f"{lineage_name}_{c}" for c in z.columns if c not in {"sample", "group", "pair_id", "lineage"}}
        z = z.drop(columns="lineage").rename(columns=rename)
        wide_parts.append(z)
    ecology = wide_parts[0]
    for z in wide_parts[1:]:
        ecology = ecology.merge(z, on=["sample", "group", "pair_id"], how="outer")

    ecology["epithelial_ifn_z"] = ecology.groupby("group")["epithelial_ifn_mhcii"].transform(lambda x: (x - x.mean()) / x.std(ddof=1))
    ecology["t_nk_cytotoxic_z"] = ecology.groupby("group")["t_nk_cytotoxic"].transform(lambda x: (x - x.mean()) / x.std(ddof=1))
    ecology["fibroblast_ecm_z"] = ecology.groupby("group")["fibroblast_ecm_broad"].transform(lambda x: (x - x.mean()) / x.std(ddof=1))
    ecology["fibroblast_compact_ecm_z"] = ecology.groupby("group")["fibroblast_ecm_compact"].transform(lambda x: (x - x.mean()) / x.std(ddof=1))
    ecology["activation_score"] = ecology[["epithelial_ifn_z", "t_nk_cytotoxic_z"]].mean(axis=1)
    ecology["activation_minus_broad_ecm"] = ecology["activation_score"] - ecology["fibroblast_ecm_z"]
    ecology["activation_minus_compact_ecm"] = ecology["activation_score"] - ecology["fibroblast_compact_ecm_z"]

    lscc = ecology[ecology["group"] == "LSCC"].copy()
    act_cut = lscc["activation_score"].median()
    ecm_cut = lscc["fibroblast_ecm_z"].median()
    ecology["ecotype"] = "not_assigned"
    is_lscc = ecology["group"].eq("LSCC")
    hi_act = ecology["activation_score"] >= act_cut
    hi_ecm = ecology["fibroblast_ecm_z"] >= ecm_cut
    ecology.loc[is_lscc & hi_act & ~hi_ecm, "ecotype"] = "activation_high_ECM_low"
    ecology.loc[is_lscc & hi_act & hi_ecm, "ecotype"] = "inflamed_ECM_high"
    ecology.loc[is_lscc & ~hi_act & hi_ecm, "ecotype"] = "activation_low_ECM_high"
    ecology.loc[is_lscc & ~hi_act & ~hi_ecm, "ecotype"] = "immune_cold_ECM_low"
    return composition, lineage, ecology


def paired_tests(lineage: pd.DataFrame, ecology: pd.DataFrame, composition: pd.DataFrame) -> pd.DataFrame:
    records = []

    def add_tests(frame: pd.DataFrame, id_cols: set[str], family: str) -> None:
        numeric = [c for c in frame.select_dtypes(include=[np.number]).columns if c not in id_cols]
        for metric in numeric:
            pivot = frame.pivot_table(index="pair_id", columns="group", values=metric, aggfunc="mean")
            pivot = pivot.dropna(subset=["LSCC", "LSCCP"]) if {"LSCC", "LSCCP"}.issubset(pivot.columns) else pd.DataFrame()
            if pivot.empty:
                continue
            try:
                test = stats.wilcoxon(pivot["LSCC"], pivot["LSCCP"], alternative="two-sided", zero_method="wilcox")
                p_value = float(test.pvalue)
            except ValueError:
                p_value = 1.0
            records.append({
                "family": family,
                "metric": metric,
                "n_pairs": len(pivot),
                "median_lscc": float(pivot["LSCC"].median()),
                "median_lsccp": float(pivot["LSCCP"].median()),
                "median_paired_delta_lscc_minus_lsccp": float((pivot["LSCC"] - pivot["LSCCP"]).median()),
                "paired_wilcox_p": p_value,
            })

    for lineage_name, frame in lineage.groupby("lineage"):
        add_tests(frame, {"pair_id", "n_cells"}, f"lineage_signature:{lineage_name}")
    add_tests(ecology, {"pair_id"}, "ecology")

    comp_wide = composition.pivot_table(
        index=["sample", "group", "pair_id"], columns="major_celltype", values="fraction", fill_value=0
    ).reset_index()
    add_tests(comp_wide, {"pair_id"}, "composition_descriptive")

    out = pd.DataFrame(records)
    out["fdr_within_family"] = out.groupby("family")["paired_wilcox_p"].transform(lambda x: bh_fdr(x).to_numpy())
    return out.sort_values(["family", "paired_wilcox_p"])


def style_axis(ax: plt.Axes, title: str, subtitle: str = "") -> None:
    ax.set_title(title, loc="left", fontsize=9, color=COLORS["ink"], pad=12)
    if subtitle:
        ax.text(0, 1.015, subtitle, transform=ax.transAxes, ha="left", va="bottom", fontsize=7, color=COLORS["muted"])
    ax.tick_params(labelsize=7, colors=COLORS["ink"], length=2)
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.6, alpha=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(COLORS["neutral"])


def save_figure(name: str, fig: plt.Figure) -> None:
    fig.savefig(FIGURES / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def paired_panel(frame: pd.DataFrame, metric: str, title: str, ylabel: str, name: str) -> None:
    pivot = frame.pivot_table(index="pair_id", columns="group", values=metric, aggfunc="mean").dropna()
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    for _, row in pivot.iterrows():
        ax.plot([0, 1], [row["LSCCP"], row["LSCC"]], color=COLORS["neutral"], linewidth=0.7, alpha=0.75)
        ax.scatter(0, row["LSCCP"], s=25, facecolor="white", edgecolor=COLORS["orange"], linewidth=0.9, zorder=3)
        ax.scatter(1, row["LSCC"], s=25, facecolor=COLORS["blue"], edgecolor="white", linewidth=0.7, zorder=3)
    p = stats.wilcoxon(pivot["LSCC"], pivot["LSCCP"]).pvalue if len(pivot) else np.nan
    ax.set_xticks([0, 1], ["Adjacent", "LSCC"])
    ax.set_ylabel(ylabel, fontsize=8)
    style_axis(ax, title, f"Paired patients, n={len(pivot)}; Wilcoxon p={p:.3g}")
    fig.tight_layout()
    save_figure(name, fig)


def make_figures(adata: ad.AnnData, composition: pd.DataFrame, lineage: pd.DataFrame, ecology: pd.DataFrame, cluster_table: pd.DataFrame) -> None:
    celltype_order = ["Epithelial", "T cell", "NK cell", "B cell", "Plasma cell", "Myeloid", "Fibroblast", "Endothelial", "Pericyte", "Mast cell"]
    palette = dict(zip(celltype_order, sns.color_palette("tab10", len(celltype_order)).as_hex()))
    coords = adata.obsm["X_umap"]

    fig, ax = plt.subplots(figsize=(4.5, 3.7))
    for label in celltype_order:
        mask = adata.obs["major_celltype"].astype(str).eq(label).to_numpy()
        if mask.any():
            ax.scatter(coords[mask, 0], coords[mask, 1], s=0.35, c=palette[label], label=label, rasterized=True, alpha=0.7)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=6, markerscale=5)
    style_axis(ax, "GSE290927 major cell types", f"LSCC + paired adjacent; {adata.n_obs:,} QC-passed cells")
    fig.tight_layout()
    save_figure("P01_GSE290927_UMAP_major_celltypes", fig)

    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    for group, color, marker in [("LSCCP", COLORS["orange"], "o"), ("LSCC", COLORS["blue"], "^")]:
        mask = adata.obs["group"].eq(group).to_numpy()
        ax.scatter(coords[mask, 0], coords[mask, 1], s=0.35, c=color, marker=marker, label=group, rasterized=True, alpha=0.55)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.legend(frameon=False, fontsize=7, markerscale=5)
    style_axis(ax, "GSE290927 tissue distribution", "Harmony-corrected embedding; shape and color encode tissue")
    fig.tight_layout()
    save_figure("P02_GSE290927_UMAP_group", fig)

    comp_plot = composition.groupby(["group", "major_celltype"], observed=True)["fraction"].median().reset_index()
    comp_plot.to_csv(TABLES / "P03_composition_source.csv", index=False)
    fig, ax = plt.subplots(figsize=(4.8, 3.5))
    order = comp_plot.groupby("major_celltype")["fraction"].mean().sort_values().index
    y = np.arange(len(order)); width = 0.36
    for offset, group, color in [(-width / 2, "LSCCP", COLORS["orange"]), (width / 2, "LSCC", COLORS["blue"])]:
        values = comp_plot[comp_plot["group"] == group].set_index("major_celltype").reindex(order)["fraction"].fillna(0)
        ax.barh(y + offset, values, height=width, color=color, edgecolor="white", label=group)
    ax.set_yticks(y, order, fontsize=6.5); ax.set_xlabel("Median within-sample fraction", fontsize=8)
    ax.legend(frameon=False, fontsize=7)
    style_axis(ax, "Major cell-type composition", "Descriptive only; dissociation and capture can affect proportions")
    fig.tight_layout()
    save_figure("P03_GSE290927_major_composition", fig)

    epi = lineage[lineage["lineage"] == "epithelial"]
    epi.to_csv(TABLES / "P04_epithelial_ifn_source.csv", index=False)
    paired_panel(epi, "ifn_mhcii", "Epithelial IFN/MHC-II program", "Mean log-normalized score", "P04_GSE290927_epithelial_IFN_MHCII")

    tnk = lineage[lineage["lineage"] == "t_nk"]
    tnk.to_csv(TABLES / "P05_tnk_cytotoxic_source.csv", index=False)
    paired_panel(tnk, "cytotoxic", "T/NK cytotoxic program", "Mean log-normalized score", "P05_GSE290927_TNK_cytotoxic")

    fib = lineage[lineage["lineage"] == "fibroblast"]
    fib.to_csv(TABLES / "P06_fibroblast_ecm_source.csv", index=False)
    paired_panel(fib, "ecm_broad", "Fibroblast ECM program", "Mean log-normalized score", "P06_GSE290927_fibroblast_ECM")

    lscc = ecology[ecology["group"] == "LSCC"].copy()
    lscc.to_csv(TABLES / "P07_lscc_ecology_source.csv", index=False)
    fig, ax = plt.subplots(figsize=(4.2, 3.3))
    ecotype_colors = {
        "activation_high_ECM_low": COLORS["blue"],
        "inflamed_ECM_high": COLORS["rose"],
        "activation_low_ECM_high": COLORS["orange"],
        "immune_cold_ECM_low": COLORS["neutral"],
    }
    for ecotype, frame in lscc.groupby("ecotype"):
        ax.scatter(frame["fibroblast_ecm_z"], frame["activation_score"], s=40, c=ecotype_colors.get(ecotype, COLORS["neutral"]), label=ecotype, edgecolor="white", linewidth=0.7)
        for _, row in frame.iterrows():
            ax.text(row["fibroblast_ecm_z"], row["activation_score"], row["sample"], fontsize=5.2, color=COLORS["muted"], ha="left", va="bottom")
    ax.axhline(lscc["activation_score"].median(), color=COLORS["neutral"], linestyle="--", linewidth=0.7)
    ax.axvline(lscc["fibroblast_ecm_z"].median(), color=COLORS["neutral"], linestyle="--", linewidth=0.7)
    ax.set_xlabel("Fibroblast ECM z-score", fontsize=8); ax.set_ylabel("Activation score", fontsize=8)
    ax.legend(frameon=False, fontsize=5.2, loc="upper left", bbox_to_anchor=(1.01, 1))
    style_axis(ax, "LSCC activation-exclusion ecology", "Ecological states only; no treatment-response labels in this cohort")
    fig.tight_layout()
    save_figure("P07_GSE290927_LSCC_activation_ECM", fig)

    heat_cols = ["epithelial_ifn_z", "t_nk_cytotoxic_z", "fibroblast_ecm_z", "activation_minus_broad_ecm"]
    heat = ecology.set_index("sample")[heat_cols].copy()
    heat = heat.loc[ecology.sort_values(["group", "pair_id"])["sample"]]
    heat.to_csv(TABLES / "P08_ecology_heatmap_source.csv")
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    sns.heatmap(heat, cmap=sns.diverging_palette(20, 240, as_cmap=True), center=0, linewidths=0.35, linecolor="white", cbar_kws={"shrink": 0.65}, ax=ax)
    ax.set_xlabel(""); ax.set_ylabel(""); ax.tick_params(axis="x", labelrotation=45, labelsize=6.5); ax.tick_params(axis="y", labelsize=6)
    style_axis(ax, "Patient-level ecology scores", "Fixed signatures; standardized within tissue group")
    fig.tight_layout()
    save_figure("P08_GSE290927_ecology_heatmap", fig)

    cluster_source = cluster_table[["leiden", "major_celltype", "top_vs_second_z_margin"]].copy()
    cluster_source.to_csv(TABLES / "P09_cluster_annotation_source.csv", index=False)

    pd.DataFrame([
        {"panel": p.name, "format": p.suffix.lstrip("."), "path": str(p)}
        for p in sorted(FIGURES.glob("P*"))
    ]).to_csv(FIGURES / "gse290927_step4_panel_index.csv", index=False)


def main() -> None:
    qc_counts_path = DATA_OUT / "GSE290927_LSCC_LSCCP_QC_counts.h5ad"
    if qc_counts_path.exists() and (OUT / "S01_sample_qc.csv").exists():
        print(f"Resuming from {qc_counts_path}")
        adata = sc.read_h5ad(qc_counts_path)
        qc = pd.read_csv(OUT / "S01_sample_qc.csv")
    else:
        qc_rows = []
        datasets = []
        for group in ("LSCC", "LSCCP"):
            for sample_dir in sorted((SOURCE / group).iterdir()):
                if not sample_dir.is_dir():
                    continue
                print(f"Reading {sample_dir.name}")
                a, qc = read_and_qc(sample_dir, group)
                datasets.append(a)
                qc_rows.append(qc)

        qc = pd.DataFrame(qc_rows).sort_values(["group", "pair_id"])
        qc.to_csv(OUT / "S01_sample_qc.csv", index=False)
        if len(qc) != 20 or set(qc["pair_id"]) != set(range(1, 11)):
            raise RuntimeError("Expected 10 LSCC and 10 paired LSCCP samples with pair IDs 1-10")

        adata = ad.concat(datasets, join="inner", merge="same", index_unique=None)
        del datasets
        adata.obs_names_make_unique()
        adata.write_h5ad(qc_counts_path, compression="gzip")

    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=3000, flavor="seurat", batch_key="sample")
    sc.tl.pca(adata, n_comps=50, use_highly_variable=True, svd_solver="arpack", random_state=SEED)
    harmony_out = hm.run_harmony(
        adata.obsm["X_pca"],
        adata.obs,
        vars_use=["sample"],
        max_iter_harmony=20,
        random_state=SEED,
    )
    harmony = harmony_out.Z_corr
    if sparse.issparse(harmony):
        harmony = harmony.toarray()
    harmony = np.asarray(harmony)
    if harmony.shape == (adata.obsm["X_pca"].shape[1], adata.n_obs):
        harmony = harmony.T
    if harmony.shape != adata.obsm["X_pca"].shape:
        raise RuntimeError(
            f"Unexpected Harmony shape {harmony.shape}; expected {adata.obsm['X_pca'].shape}"
        )
    adata.obsm["X_pca_harmony"] = harmony.astype(np.float32, copy=False)
    sc.pp.neighbors(adata, n_neighbors=20, n_pcs=40, use_rep="X_pca_harmony", random_state=SEED)
    sc.tl.umap(adata, min_dist=0.35, spread=1.0, random_state=SEED)
    sc.tl.leiden(adata, resolution=0.9, random_state=SEED, flavor="igraph", n_iterations=2)

    cluster_table, coverage = annotate_major_clusters(adata)
    marker_table = make_marker_table(adata)
    cluster_table.to_csv(OUT / "S02_cluster_annotation_scores.csv", index=False)
    coverage.to_csv(OUT / "S03_marker_and_signature_coverage.csv", index=False)
    marker_table.to_csv(OUT / "S04_cluster_top_markers.csv", index=False)

    composition, lineage, ecology = sample_level_tables(adata)
    tests = paired_tests(lineage, ecology, composition)
    composition.to_csv(OUT / "S05_sample_celltype_composition.csv", index=False)
    lineage.to_csv(OUT / "S06_sample_lineage_signature_scores.csv", index=False)
    ecology.to_csv(OUT / "S07_sample_activation_exclusion_ecology.csv", index=False)
    tests.to_csv(OUT / "S08_paired_lscc_vs_adjacent_tests.csv", index=False)

    adata.write_h5ad(DATA_OUT / "GSE290927_LSCC_LSCCP_annotated_log1p.h5ad", compression="gzip")
    make_figures(adata, composition, lineage, ecology, cluster_table)

    best = tests.sort_values("paired_wilcox_p").head(10)
    lines = [
        "# GSE290927 LSCC full single-cell transfer analysis",
        "",
        "## Cohort and workflow",
        "",
        f"- Samples: 10 LSCC and 10 matched adjacent tissues; QC-passed cells: {adata.n_obs:,}.",
        f"- Genes retained across samples: {adata.n_vars:,}; Leiden clusters: {adata.obs['leiden'].nunique()}.",
        "- QC includes per-sample gene/count/mitochondrial thresholds and Scrublet doublet calls when available.",
        "- Integration uses 3,000 highly variable genes, 50 PCs, Harmony by sample, a 20-neighbor graph, UMAP, and Leiden clustering.",
        "- Major annotations are cluster-level and aligned to canonical/author marker programs.",
        "",
        "## Strongest paired LSCC-versus-adjacent results",
        "",
    ]
    for row in best.itertuples():
        lines.append(
            f"- `{row.family} / {row.metric}`: n={row.n_pairs}, median paired delta="
            f"{row.median_paired_delta_lscc_minus_lsccp:.3g}, p={row.paired_wilcox_p:.3g}, "
            f"within-family FDR={row.fdr_within_family:.3g}."
        )
    lines += [
        "",
        "## Interpretation guardrails",
        "",
        "- GSE290927 contains no immunotherapy outcomes; it tests LSCC transferability of ecological states, not treatment prediction.",
        "- LSCC epithelial cells are labeled tumor-derived epithelial. A definitive malignant-cell label requires a CNV-aware second pass.",
        "- Cell-composition comparisons are descriptive because tissue dissociation and capture efficiency can change abundance.",
        "- Inferential tests use ten matched patient pairs. Cells are never treated as independent replicates.",
    ]
    (OUT / "gse290927_lscc_full_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(OUT / "gse290927_lscc_full_summary.md")


if __name__ == "__main__":
    main()
