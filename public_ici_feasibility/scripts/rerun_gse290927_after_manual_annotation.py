#!/usr/bin/env python3
"""Apply marker-QA cluster labels and regenerate GSE290927 transfer results."""

from pathlib import Path

import pandas as pd
import scanpy as sc

from run_gse290927_lscc_full_scanpy import (
    DATA_OUT,
    FIGURES,
    MANUAL_CLUSTER_OVERRIDES,
    OUT,
    TABLES,
    make_figures,
    paired_tests,
    sample_level_tables,
)


def main():
    source = DATA_OUT / "GSE290927_LSCC_LSCCP_annotated_log1p.h5ad"
    target = DATA_OUT / "GSE290927_LSCC_LSCCP_annotated_manualQA_log1p.h5ad"
    adata = sc.read_h5ad(source)

    cluster_table = pd.read_csv(OUT / "S02_cluster_annotation_scores.csv", dtype={"leiden": str})
    if "auto_major_celltype" not in cluster_table.columns:
        cluster_table["auto_major_celltype"] = cluster_table["major_celltype"]
    cluster_table["major_celltype"] = cluster_table["auto_major_celltype"]
    cluster_table["annotation_basis"] = "automatic marker-score label"

    adata.obs["auto_major_celltype"] = adata.obs["major_celltype"].astype(str)
    mapping = cluster_table.set_index("leiden")["auto_major_celltype"].to_dict()
    override_rows = []
    for cluster, (label, reason) in MANUAL_CLUSTER_OVERRIDES.items():
        mapping[cluster] = label
        mask = cluster_table["leiden"].eq(cluster)
        cluster_table.loc[mask, "major_celltype"] = label
        cluster_table.loc[mask, "annotation_basis"] = "manual marker QA: " + reason
        override_rows.append(
            {
                "leiden": cluster,
                "auto_major_celltype": cluster_table.loc[mask, "auto_major_celltype"].iloc[0],
                "manual_major_celltype": label,
                "marker_reason": reason,
                "n_cells": int(adata.obs["leiden"].astype(str).eq(cluster).sum()),
            }
        )

    adata.obs["major_celltype"] = (
        adata.obs["leiden"].astype(str).map(mapping).astype("category")
    )
    composition, lineage, ecology = sample_level_tables(adata)
    tests = paired_tests(lineage, ecology, composition)

    original = OUT / "S02_cluster_annotation_scores_auto.csv"
    if not original.exists():
        pd.read_csv(OUT / "S02_cluster_annotation_scores.csv").to_csv(original, index=False)
    cluster_table.to_csv(OUT / "S02_cluster_annotation_scores.csv", index=False)
    pd.DataFrame(override_rows).to_csv(OUT / "S09_manual_annotation_overrides.csv", index=False)
    composition.to_csv(OUT / "S05_sample_celltype_composition.csv", index=False)
    lineage.to_csv(OUT / "S06_sample_lineage_signature_scores.csv", index=False)
    ecology.to_csv(OUT / "S07_sample_activation_exclusion_ecology.csv", index=False)
    tests.to_csv(OUT / "S08_paired_lscc_vs_adjacent_tests.csv", index=False)

    adata.write_h5ad(target, compression="gzip")
    make_figures(adata, composition, lineage, ecology, cluster_table)

    best = tests.sort_values("paired_wilcox_p").head(12)
    lines = [
        "# GSE290927 LSCC full single-cell transfer analysis",
        "",
        "## Cohort and workflow",
        "",
        f"- Samples: 10 LSCC and 10 matched adjacent tissues; QC-passed cells: {adata.n_obs:,}.",
        f"- Genes retained across samples: {adata.n_vars:,}; Leiden clusters: {adata.obs['leiden'].nunique()}.",
        "- Integration uses 3,000 highly variable genes, 50 PCs, Harmony by sample, a 20-neighbor graph, UMAP, and Leiden clustering.",
        f"- Manual marker QA corrected {len(MANUAL_CLUSTER_OVERRIDES)} clusters, especially HLA-II/C1Q/CD14 APC clusters initially mislabeled as T/NK.",
        "- Doublet-like mixed clusters are excluded from epithelial, T/NK, and fibroblast signature summaries.",
        "",
        "## Strongest paired LSCC-versus-adjacent results after marker QA",
        "",
    ]
    for row in best.itertuples():
        lines.append(
            f"- `{row.family} / {row.metric}`: n={row.n_pairs}, "
            f"median paired delta={row.median_paired_delta_lscc_minus_lsccp:.3g}, "
            f"p={row.paired_wilcox_p:.3g}, within-family FDR={row.fdr_within_family:.3g}."
        )
    lines += [
        "",
        "## Interpretation guardrails",
        "",
        "- GSE290927 contains no immunotherapy outcomes; it tests LSCC transferability of ecological states, not treatment prediction.",
        "- LSCC epithelial cells are labeled tumor-derived epithelial. Definitive malignant-cell calls require CNV-aware analysis.",
        "- Cell-composition comparisons are descriptive because dissociation and capture efficiency can change abundance.",
        "- Inferential tests use ten matched patient pairs. Cells are never treated as independent replicates.",
    ]
    (OUT / "gse290927_lscc_full_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(OUT / "gse290927_lscc_full_summary.md")


if __name__ == "__main__":
    main()
