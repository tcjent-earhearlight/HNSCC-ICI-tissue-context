#!/usr/bin/env python3
"""Add refined marker-based cell states to the manually QA'd GSE290927 object."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "GSE290927"
OUT = ROOT / "results" / "gse290927_lscc_full"
FIG = ROOT / "figures_gse290927_step4"
TABLES = ROOT / "figure_source_tables" / "gse290927_lscc_full"

REFINED = {
    "0": ("Treg", "ICOS/CTLA4/IL2RA/IKZF2/TIGIT"),
    "1": ("Inflammatory neutrophil-like myeloid", "CXCL8/S100A8/S100A9/AQP9"),
    "2": ("Memory-like T cell", "IL7R/BCL11B/CAMK4/CD2"),
    "3": ("Gamma-delta/NK-like T cell", "CCL5/TRG-AS1/NKG7/CD96"),
    "4": ("CD8 cytotoxic T/NK", "CD8A/NKG7/GZMA/GZMB/CCL5"),
    "5": ("ECM-rich CAF", "COL1A1/COL1A2/COL3A1/COL5A2/LUM"),
    "6": ("DCN-CFD fibroblast", "DCN/CFD/MGP/CCDC80/FBLN1"),
    "7": ("IGFBP5-NNMT fibroblast", "IGFBP5/NNMT/DCN/MGP/COL6A2"),
    "8": ("Basal epithelial", "KRT5/KRT17/TP63/S100A2/EGFR"),
    "9": ("STATH secretory epithelial", "STATH/SCGB3A1/LAMC2"),
    "10": ("KRT19-CLDN luminal epithelial", "KRT19/CLDN4/CLDN7/TACSTD2"),
    "11": ("C1Q macrophage", "C1QA/C1QB/C1QC/TYROBP/LYZ"),
    "12": ("CD14-KYNU macrophage", "CD14/KYNU/MS4A7/FCER1G/TYROBP"),
    "13": ("KRT6 activated basal epithelial", "KRT5/KRT14/KRT6A/SFN/PERP"),
    "14": ("Plasma-myeloid doublet", "IGHG/MZB1 mixed with C1Q/IL1B"),
    "15": ("B cell", "MS4A1/BANK1/CD79A/CD37"),
    "16": ("Vascular endothelial", "PECAM1/VWF/EMCN/ADGRL4"),
    "17": ("Glandular epithelial", "SLPI/PIGR/WFDC2/AZGP1/PIP"),
    "18": ("Stress-keratinizing epithelial", "GSTP1/KRT5/KRT6A/KRT17/SFN"),
    "19": ("Pericyte-myofibroblast", "RGS5/ACTA2/TAGLN/MYL9/CALD1"),
    "20": ("HLA-II dendritic/APC", "HLA-II/CD83/CD86/GPR183/CIITA"),
    "21": ("CSF3R neutrophil", "CSF3R/S100A8/S100A9/CXCL8"),
    "22": ("Plasma cell", "MZB1/XBP1/JCHAIN/IGHG"),
    "23": ("LAMC2-COL17A1 invasive epithelial", "LAMC2/LAMA3/LAMB3/COL17A1/SERPINE1"),
    "24": ("Plasma-myeloid doublet", "IGH/JCHAIN mixed with MMP12/S100A8"),
    "25": ("Plasma-fibroblast doublet", "IGH mixed with COL1A1/ACTA2/POSTN"),
    "26": ("CCL21 lymphatic endothelial", "CCL21/MMRN1/GNG11/ECSCR"),
    "27": ("IgA plasma cell", "IGHA1/JCHAIN/MZB1/IGKC"),
    "28": ("IgG plasma cell", "IGHG1/IGKC/MZB1"),
    "29": ("Ciliated epithelial", "CAPS/RSPH1/DNAH12/C20orf85"),
    "30": ("Mast cell", "CPA3/TPSAB1/TPSB2/KIT/HPGDS"),
    "31": ("B cell", "BANK1/MS4A1/CD37/CD79A"),
}

MARKERS = [
    "EPCAM", "KRT5", "KRT19", "COL17A1", "LAMC2", "PIGR", "CAPS",
    "CD3D", "CD8A", "IL7R", "FOXP3", "NKG7", "GZMB",
    "MS4A1", "MZB1", "LYZ", "C1QA", "S100A8", "CD83",
    "COL1A1", "DCN", "POSTN", "PECAM1", "CCL21", "RGS5", "TPSAB1",
]


def bh_adjust(p_values):
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    ranked = p_values[order] * len(p_values) / np.arange(1, len(p_values) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(ranked)
    out[order] = np.minimum(ranked, 1.0)
    return out


def save(fig, stem):
    fig.savefig(FIG / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    source = DATA / "GSE290927_LSCC_LSCCP_annotated_manualQA_log1p.h5ad"
    target = DATA / "GSE290927_LSCC_LSCCP_annotated_refined_log1p.h5ad"
    adata = sc.read_h5ad(source)
    mapping = {cluster: label for cluster, (label, _) in REFINED.items()}
    adata.obs["refined_celltype"] = (
        adata.obs["leiden"].astype(str).map(mapping).astype("category")
    )
    adata.obs["epithelial_origin"] = "Non-epithelial"
    epithelial = adata.obs["major_celltype"].eq("Epithelial")
    adata.obs.loc[epithelial & adata.obs["group"].eq("LSCC"), "epithelial_origin"] = (
        "LSCC tumor-derived epithelial (CNV-unverified)"
    )
    adata.obs.loc[epithelial & adata.obs["group"].eq("LSCCP"), "epithelial_origin"] = (
        "Paired adjacent epithelial"
    )
    adata.obs["epithelial_origin"] = adata.obs["epithelial_origin"].astype("category")

    annotation = pd.DataFrame(
        [
            {
                "leiden": cluster,
                "refined_celltype": label,
                "marker_basis": reason,
                "n_cells": int(adata.obs["leiden"].astype(str).eq(cluster).sum()),
                "lscc_fraction": float(
                    adata.obs.loc[adata.obs["leiden"].astype(str).eq(cluster), "group"].eq("LSCC").mean()
                ),
            }
            for cluster, (label, reason) in REFINED.items()
        ]
    ).sort_values("leiden", key=lambda x: x.astype(int))
    annotation.to_csv(OUT / "S10_refined_cluster_annotation.csv", index=False)

    counts = (
        adata.obs.groupby(["sample", "group", "pair_id", "refined_celltype"], observed=True)
        .size().rename("n_cells").reset_index()
    )
    categories = list(adata.obs["refined_celltype"].cat.categories)
    sample_meta = adata.obs[["sample", "group", "pair_id"]].drop_duplicates()
    grid = sample_meta.assign(key=1).merge(
        pd.DataFrame({"refined_celltype": categories, "key": 1}), on="key"
    ).drop(columns="key")
    counts = grid.merge(counts, on=["sample", "group", "pair_id", "refined_celltype"], how="left")
    counts["n_cells"] = counts["n_cells"].fillna(0).astype(int)
    counts["fraction"] = counts["n_cells"] / counts.groupby("sample")["n_cells"].transform("sum")
    counts.to_csv(OUT / "S11_refined_sample_composition.csv", index=False)

    tests = []
    for celltype, frame in counts.groupby("refined_celltype", observed=True):
        wide = frame.pivot(index="pair_id", columns="group", values="fraction").dropna()
        delta = wide["LSCC"] - wide["LSCCP"]
        p = stats.wilcoxon(wide["LSCC"], wide["LSCCP"], alternative="two-sided", method="exact").pvalue
        tests.append(
            {
                "refined_celltype": celltype,
                "n_pairs": len(wide),
                "median_lscc": wide["LSCC"].median(),
                "median_lsccp": wide["LSCCP"].median(),
                "median_paired_delta": delta.median(),
                "paired_wilcox_p": p,
            }
        )
    tests = pd.DataFrame(tests)
    tests["fdr_bh"] = bh_adjust(tests["paired_wilcox_p"])
    tests.sort_values("paired_wilcox_p").to_csv(OUT / "S12_refined_composition_paired_tests.csv", index=False)

    adata.write_h5ad(target, compression="gzip")

    sns.set_theme(style="white", font_scale=0.8)
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    palette = dict(zip(categories, sns.color_palette("husl", len(categories))))
    for celltype in categories:
        mask = adata.obs["refined_celltype"].eq(celltype).to_numpy()
        ax.scatter(
            adata.obsm["X_umap"][mask, 0], adata.obsm["X_umap"][mask, 1],
            s=0.35, alpha=0.55, color=palette[celltype], label=celltype, rasterized=True,
        )
    ax.set(xlabel="UMAP 1", ylabel="UMAP 2", title="GSE290927 refined cell states")
    ax.legend(frameon=False, fontsize=4.6, ncol=2, loc="upper left", bbox_to_anchor=(1.01, 1))
    sns.despine(ax=ax)
    save(fig, "P09_GSE290927_UMAP_refined_celltypes")

    present = [gene for gene in MARKERS if gene in adata.var_names]
    dp = sc.pl.dotplot(
        adata,
        present,
        groupby="refined_celltype",
        standard_scale="var",
        dendrogram=False,
        swap_axes=True,
        show=False,
        return_fig=True,
    )
    dp.savefig(FIG / "P10_GSE290927_refined_marker_dotplot.png", dpi=300, bbox_inches="tight")
    dp.savefig(FIG / "P10_GSE290927_refined_marker_dotplot.pdf", bbox_inches="tight")
    plt.close("all")

    selected = tests.sort_values("paired_wilcox_p").head(10)["refined_celltype"].tolist()
    plot_data = counts.loc[counts.refined_celltype.isin(selected)].copy()
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    sns.boxplot(
        data=plot_data,
        x="refined_celltype",
        y="fraction",
        hue="group",
        hue_order=["LSCCP", "LSCC"],
        palette={"LSCCP": "#2F6F9F", "LSCC": "#D98C30"},
        fliersize=0,
        ax=ax,
    )
    ax.set(xlabel="", ylabel="Cell fraction", title="Refined states: LSCC versus paired adjacent")
    ax.tick_params(axis="x", rotation=55, labelsize=6)
    ax.legend(frameon=False, fontsize=7)
    sns.despine(ax=ax)
    save(fig, "P11_GSE290927_refined_composition")

    heat = counts.pivot_table(
        index="sample", columns="refined_celltype", values="fraction", fill_value=0
    )
    order = sample_meta.sort_values(["group", "pair_id"])["sample"]
    heat = heat.loc[order]
    heat = heat.loc[:, heat.mean().sort_values(ascending=False).head(18).index]
    heat = np.log1p(heat * 100)
    TABLES.mkdir(parents=True, exist_ok=True)
    heat.to_csv(TABLES / "P12_refined_composition_heatmap_source.csv")
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    sns.heatmap(heat, cmap="viridis", linewidths=0.25, linecolor="white", ax=ax, cbar_kws={"shrink": 0.65})
    ax.set(xlabel="", ylabel="", title="Patient-level refined state composition")
    ax.tick_params(axis="x", rotation=55, labelsize=5.5)
    ax.tick_params(axis="y", labelsize=5.5)
    save(fig, "P12_GSE290927_refined_composition_heatmap")

    panel_rows = []
    for path in sorted(FIG.glob("P*")):
        if path.suffix.lower() not in {".png", ".pdf"}:
            continue
        panel_rows.append(
            {"panel": path.name, "format": path.suffix.lstrip("."), "path": str(path.resolve())}
        )
    pd.DataFrame(panel_rows).to_csv(FIG / "gse290927_step4_panel_index.csv", index=False)

    print(target)


if __name__ == "__main__":
    main()
