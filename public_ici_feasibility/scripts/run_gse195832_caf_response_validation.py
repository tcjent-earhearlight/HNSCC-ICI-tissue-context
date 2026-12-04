#!/usr/bin/env python3
"""Patient-level pretreatment CAF/ECM response validation in GSE195832."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
import seaborn as sns
from scipy.stats import mannwhitneyu, rankdata
from sklearn.metrics import roc_auc_score, roc_curve


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "GSE195832"
OUT = ROOT / "results" / "gse195832_caf_response"
FIG = ROOT / "figures_gse195832_caf_response"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

SIGNATURES = {
    "ifn_mhcii": [
        "HLA-DRA", "HLA-DRB1", "HLA-DPA1", "HLA-DPB1", "HLA-DQA1",
        "HLA-DQB1", "CD74", "STAT1", "IRF1", "IFI27", "IFITM1", "CXCL10", "CIITA",
    ],
    "cytotoxic": ["CD8A", "CD8B", "GZMB", "GZMA", "PRF1", "NKG7", "GNLY", "IFNG"],
    "ecm_broad": ["COL1A1", "COL1A2", "COL3A1", "FN1", "POSTN", "ACTA2", "TAGLN", "DCN", "LUM"],
    "ecm_compact": ["COL17A1", "MMP1", "TTN", "GPNMB"],
}

COLORS = {"Non-responder": "#6F7782", "Responder": "#C43B3B"}


def zscore(values):
    values = np.asarray(values, dtype=float)
    sd = np.nanstd(values, ddof=1)
    return (values - np.nanmean(values)) / sd if sd > 0 else np.zeros_like(values)


def read_hncaf_sets(path, top_n=30):
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb["Sheet2"]
    rows = list(ws.iter_rows(values_only=True))
    header_i = next(i for i, row in enumerate(rows) if "cluster" in row)
    cols = {value: j for j, value in enumerate(rows[header_i]) if value is not None}
    records = []
    for row in rows[header_i + 1 :]:
        if row[cols["cluster"]] is None:
            continue
        records.append(
            {
                "cluster": int(row[cols["cluster"]]),
                "gene": str(row[cols["gene"]]),
                "avg_logFC": float(row[cols["avg_logFC"]]),
                "p_val_adj": float(row[cols["p_val_adj"]]),
            }
        )
    markers = pd.DataFrame(records)
    markers = markers.query("avg_logFC > 0").sort_values(
        ["cluster", "avg_logFC"], ascending=[True, False]
    )
    sets = {
        f"HNCAF-{cluster}": group.head(top_n)["gene"].drop_duplicates().tolist()
        for cluster, group in markers.groupby("cluster")
    }
    return sets, markers


def auc_ci(y, score, seed=20260801, n_boot=2000):
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    auc = roc_auc_score(y, score)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        boots.append(roc_auc_score(y[idx], score[idx]))
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return auc, lo, hi


def permutation_p(y, score, seed=20260801, n_perm=10000):
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    observed = abs(roc_auc_score(y, score) - 0.5)
    ranks = rankdata(score, method="average")
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    rng = np.random.default_rng(seed)
    extreme = 0
    for _ in range(n_perm):
        positive_idx = rng.choice(len(y), size=n_pos, replace=False)
        rank_sum = ranks[positive_idx].sum()
        auc = (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
        extreme += abs(auc - 0.5) >= observed
    return (extreme + 1) / (n_perm + 1)


def save_figure(fig, stem):
    fig.savefig(FIG / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    metadata = pd.read_csv(DATA / "clinical" / "metadata_TJcohort.csv", index_col=0)
    metadata = metadata.loc[metadata["Treatment"].eq("Pre-Treated")].copy()
    metadata["response"] = np.where(
        metadata["Clinical Response(Primary_Site_TE)"].isin(["Responder", "Complete Responder"]),
        "Responder",
        "Non-responder",
    )
    metadata["response_binary"] = metadata["response"].eq("Responder").astype(int)

    counts = pd.read_csv(DATA / "clinical" / "TJcohort_featurecounts_symbol.tsv", sep="\t")
    counts = counts.groupby("symbol", sort=False).sum(numeric_only=True)
    samples = metadata["Sample"].tolist()
    missing_samples = sorted(set(samples) - set(counts.columns))
    if missing_samples:
        raise ValueError(f"Expression matrix is missing samples: {missing_samples}")
    counts = counts[samples]
    log_cpm = np.log1p(counts.div(counts.sum(axis=0), axis=1) * 1e6)

    hncaf_sets, hncaf_markers = read_hncaf_sets(
        DATA / "supplement" / "ccr-21-3570_supplementary_table_s2.xlsx"
    )
    all_sets = {**SIGNATURES, **hncaf_sets}
    coverage_rows = []
    scores = pd.DataFrame(index=samples)
    for name, genes in all_sets.items():
        present = [gene for gene in genes if gene in log_cpm.index]
        coverage_rows.append(
            {
                "signature": name,
                "n_defined": len(genes),
                "n_present": len(present),
                "present_genes": ";".join(present),
                "missing_genes": ";".join(sorted(set(genes) - set(present))),
            }
        )
        scores[name] = log_cpm.loc[present].mean(axis=0) if present else np.nan

    scores["activation"] = (zscore(scores["ifn_mhcii"]) + zscore(scores["cytotoxic"])) / 2
    scores["activation_minus_broad_ecm"] = scores["activation"] - zscore(scores["ecm_broad"])
    scores["activation_minus_compact_ecm"] = scores["activation"] - zscore(scores["ecm_compact"])
    scores = scores.reset_index(names="Sample").merge(
        metadata[
            ["Patient", "Sample", "Therapy", "Clinical Response(Primary_Site_TE)", "response", "response_binary", "Batch"]
        ],
        on="Sample",
        how="left",
        validate="one_to_one",
    )

    test_names = list(all_sets) + ["activation", "activation_minus_broad_ecm", "activation_minus_compact_ecm"]
    test_rows = []
    for i, name in enumerate(test_names):
        response = scores.loc[scores["response_binary"].eq(1), name].dropna()
        nonresponse = scores.loc[scores["response_binary"].eq(0), name].dropna()
        p_mw = mannwhitneyu(response, nonresponse, alternative="two-sided").pvalue
        auc, lo, hi = auc_ci(scores["response_binary"], scores[name], seed=20260801 + i)
        test_rows.append(
            {
                "score": name,
                "n_responder": len(response),
                "n_nonresponder": len(nonresponse),
                "median_responder": response.median(),
                "median_nonresponder": nonresponse.median(),
                "response_auc": auc,
                "auc_ci_low": lo,
                "auc_ci_high": hi,
                "mann_whitney_p": p_mw,
                "permutation_p": permutation_p(
                    scores["response_binary"], scores[name], seed=20260801 + i
                ),
            }
        )
    tests = pd.DataFrame(test_rows).sort_values("permutation_p")
    p = tests["permutation_p"].to_numpy()
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    tests["fdr_bh"] = np.minimum(adjusted, 1.0)

    pd.DataFrame(coverage_rows).to_csv(OUT / "S01_signature_gene_coverage.csv", index=False)
    scores.to_csv(OUT / "S02_pretreatment_patient_scores.csv", index=False)
    tests.to_csv(OUT / "S03_response_tests.csv", index=False)
    hncaf_markers.to_csv(OUT / "S04_hncaf_published_markers.csv", index=False)

    sns.set_theme(style="whitegrid", font_scale=0.9)
    plot_scores = [
        ("ecm_compact", "Compact ECM"),
        ("activation_minus_compact_ecm", "Activation - compact ECM"),
        ("HNCAF-0", "HNCAF-0 expression proxy"),
        ("HNCAF-3", "HNCAF-3 expression proxy"),
    ]
    for idx, (name, title) in enumerate(plot_scores, start=1):
        fig, ax = plt.subplots(figsize=(3.0, 3.0))
        sns.boxplot(
            data=scores,
            x="response",
            y=name,
            order=["Non-responder", "Responder"],
            palette=COLORS,
            width=0.55,
            fliersize=0,
            ax=ax,
        )
        sns.stripplot(
            data=scores,
            x="response",
            y=name,
            order=["Non-responder", "Responder"],
            color="#20242A",
            jitter=0.14,
            size=4,
            ax=ax,
        )
        row = tests.loc[tests["score"].eq(name)].iloc[0]
        ax.set_title(f"{title}\nAUC={row.response_auc:.2f}, P={row.permutation_p:.3f}", fontsize=10)
        ax.set_xlabel("")
        ax.set_ylabel("Fixed score")
        ax.tick_params(axis="x", rotation=18)
        sns.despine(ax=ax)
        save_figure(fig, f"P{idx:02d}_{name}")

    fig, ax = plt.subplots(figsize=(3.2, 3.2))
    for name, color, label in [
        ("ecm_compact", "#2B6CB0", "Compact ECM"),
        ("activation_minus_compact_ecm", "#C43B3B", "Activation - ECM"),
        ("HNCAF-3", "#2F855A", "HNCAF-3 proxy"),
    ]:
        fpr, tpr, _ = roc_curve(scores["response_binary"], scores[name])
        auc = roc_auc_score(scores["response_binary"], scores[name])
        ax.plot(fpr, tpr, lw=1.8, color=color, label=f"{label} ({auc:.2f})")
    ax.plot([0, 1], [0, 1], ls="--", color="#A0A5AC", lw=1)
    ax.set(xlabel="1 - specificity", ylabel="Sensitivity", title="Pretreatment response discrimination")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_aspect("equal")
    sns.despine(ax=ax)
    save_figure(fig, "P05_response_roc")

    top = tests.head(8).copy().sort_values("response_auc")
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    ax.errorbar(
        top["response_auc"],
        top["score"],
        xerr=[top["response_auc"] - top["auc_ci_low"], top["auc_ci_high"] - top["response_auc"]],
        fmt="o",
        color="#2B6CB0",
        ecolor="#7A8592",
        capsize=2,
    )
    ax.axvline(0.5, color="#A0A5AC", ls="--", lw=1)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Response AUC (bootstrap 95% CI)")
    ax.set_ylabel("")
    ax.set_title("Fixed-score ranking")
    sns.despine(ax=ax)
    save_figure(fig, "P06_score_auc_forest")

    key = tests.loc[
        tests["score"].isin(["ecm_compact", "activation_minus_compact_ecm", "HNCAF-0", "HNCAF-3"])
    ].copy()
    report = [
        "# GSE195832 pretreatment CAF/ECM validation",
        "",
        f"- Analysis unit: patient (n={len(scores)}; responders={scores.response_binary.sum()}, non-responders={(1-scores.response_binary).sum()}).",
        "- Responder definition follows the source paper: Responder/Complete Responder; Minimal Responder is grouped with Non-Responder.",
        "- Scores are fixed before outcome testing and calculated from log1p-CPM pretreatment bulk RNA counts.",
        "- HNCAF expression proxies use the top 30 published positive DE genes per CAF cluster; these are not VIPER protein-activity scores.",
        "",
        "## Key tests",
        "",
    ]
    for row in key.itertuples():
        report.append(
            f"- {row.score}: response AUC {row.response_auc:.3f} "
            f"(95% CI {row.auc_ci_low:.3f}-{row.auc_ci_high:.3f}), "
            f"permutation p={row.permutation_p:.4f}, FDR={row.fdr_bh:.4f}."
        )
    report += [
        "",
        "## Guardrails",
        "",
        "- This cohort supports a CAF/ECM response mechanism but does not provide spatial compartments.",
        "- Treatment includes nivolumab alone and nivolumab plus tadalafil; all primary tests are unadjusted and exploratory.",
        "- The public metadata contain an implausible age value for TJU033; age was not used in this analysis.",
    ]
    (OUT / "gse195832_caf_response_summary.md").write_text("\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
