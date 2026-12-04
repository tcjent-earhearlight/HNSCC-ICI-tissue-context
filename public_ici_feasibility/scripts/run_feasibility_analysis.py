from __future__ import annotations

import gzip
import math
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

RNG = np.random.default_rng(20260731)

SIGNATURES = {
    "gse290927_myeloid_inflammation": [
        "IL1B",
        "CXCL8",
        "PTGS2",
        "CXCL1",
        "CXCL2",
        "CXCL3",
        "MMP9",
        "IL1A",
    ],
    "ifn_mhc_ii_antigen_presentation": [
        "STAT1",
        "IRF1",
        "IFNG",
        "CXCL9",
        "CXCL10",
        "CD74",
        "HLA-DRA",
        "HLA-DRB1",
        "HLA-DPA1",
        "HLA-DPB1",
        "HLA-DQA1",
        "HLA-DQB1",
        "CIITA",
    ],
    "t_cell_cytotoxic_inflamed": [
        "CD8A",
        "CD8B",
        "GZMA",
        "GZMB",
        "PRF1",
        "NKG7",
        "CCL5",
        "CXCL9",
        "CXCL10",
        "IFNG",
    ],
    "ecm_fibroblast_remodeling": [
        "COL1A1",
        "COL1A2",
        "COL3A1",
        "COL5A1",
        "FN1",
        "MMP1",
        "MMP2",
        "MMP9",
        "SPP1",
        "ITGB1",
        "COL17A1",
        "GPNMB",
        "TTN",
    ],
    "cholinergic_chrm3_axis": ["CHRM3", "CHRNA7", "ACHE", "BCHE", "CHAT", "SLC5A7"],
    "mechanosensory_piezo_ecm_axis": ["PIEZO2", "PIEZO1", "TRPV4", "ITGB1", "FN1", "COL1A1"],
    "gse226_cd45_published_six_gene": ["DDX4", "COL17A1", "HBA1", "MMP1", "GPNMB", "TTN"],
    "gse226_cd45_ecm_resistance_core": ["COL17A1", "MMP1", "TTN", "GPNMB"],
}


def parse_geo_matrix_metadata(path: Path) -> pd.DataFrame:
    rows: dict[str, list[str]] = {}
    characteristics: dict[str, list[str]] = {}
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("!series_matrix_table_begin"):
                break
            if not line.startswith("!Sample_"):
                continue
            parts = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")]
            key = parts[0]
            vals = parts[1:]
            if key == "!Sample_characteristics_ch1":
                parsed = [v.split(":", 1) if ":" in v else [v, ""] for v in vals]
                names = [p[0].strip() for p in parsed]
                if len(set(names)) == 1:
                    characteristics[names[0]] = [p[1].strip() for p in parsed]
            elif key not in rows:
                rows[key.replace("!Sample_", "")] = vals
    meta = pd.DataFrame(rows)
    for key, vals in characteristics.items():
        meta[key] = vals
    return meta


def bh_fdr(pvals: pd.Series) -> pd.Series:
    p = pvals.astype(float).to_numpy()
    order = np.argsort(p)
    ranked = np.empty_like(p)
    n = len(p)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        idx = order[i]
        val = min(prev, p[idx] * n / (i + 1))
        ranked[idx] = val
        prev = val
    return pd.Series(ranked, index=pvals.index)


def to_md_table(df: pd.DataFrame, max_rows: int | None = None) -> str:
    if max_rows is not None:
        df = df.head(max_rows)
    if df.empty:
        return "_No rows._"
    work = df.copy()
    for col in work.columns:
        work[col] = work[col].map(lambda x: f"{x:.4g}" if isinstance(x, float) and np.isfinite(x) else str(x))
    header = "| " + " | ".join(work.columns) + " |"
    sep = "| " + " | ".join(["---"] * len(work.columns)) + " |"
    rows = ["| " + " | ".join(map(str, row)) + " |" for row in work.to_numpy()]
    return "\n".join([header, sep, *rows])


def zscore_rows(expr: pd.DataFrame) -> pd.DataFrame:
    means = expr.mean(axis=1)
    sds = expr.std(axis=1, ddof=0).replace(0, np.nan)
    return expr.sub(means, axis=0).div(sds, axis=0)


def score_signatures(expr_gene_by_sample: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    expr = expr_gene_by_sample.copy()
    expr.index = expr.index.astype(str).str.upper()
    expr = expr[~expr.index.str.startswith(("NEG_CTRL", "POS_CTRL"))]
    expr = expr.groupby(expr.index).mean()
    z = zscore_rows(expr)
    score_map = {}
    presence = []
    for sig, genes in SIGNATURES.items():
        present = [g for g in genes if g in z.index]
        presence.append(
            {
                "signature": sig,
                "n_requested": len(genes),
                "n_present": len(present),
                "present_genes": ";".join(present),
                "missing_genes": ";".join([g for g in genes if g not in z.index]),
            }
        )
        if len(present) >= 2:
            score_map[sig] = z.loc[present].mean(axis=0)
        elif len(present) == 1:
            score_map[sig] = z.loc[present[0]]
    return pd.DataFrame(score_map), pd.DataFrame(presence)


def perm_pvalue(x: np.ndarray, y: np.ndarray, n_perm: int = 10000) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    observed = abs(np.nanmean(x) - np.nanmean(y))
    pooled = np.concatenate([x, y])
    n_x = len(x)
    count = 1
    for _ in range(n_perm):
        perm = RNG.permutation(pooled)
        diff = abs(np.nanmean(perm[:n_x]) - np.nanmean(perm[n_x:]))
        if diff >= observed:
            count += 1
    return count / (n_perm + 1)


def auc_rank_biserial(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    values = pd.Series(np.concatenate([x, y]))
    ranks = values.rank(method="average").to_numpy()
    n_x, n_y = len(x), len(y)
    rank_sum_x = ranks[:n_x].sum()
    u = rank_sum_x - n_x * (n_x + 1) / 2
    auc = u / (n_x * n_y)
    return float(auc), float(2 * auc - 1)


def compare_groups(scores: pd.DataFrame, meta: pd.DataFrame, group_col: str, positive: str, negative: str, dataset: str) -> pd.DataFrame:
    rows = []
    for score in scores.columns:
        joined = meta[[group_col]].join(scores[[score]], how="inner").dropna()
        x = joined.loc[joined[group_col] == positive, score].astype(float).to_numpy()
        y = joined.loc[joined[group_col] == negative, score].astype(float).to_numpy()
        if len(x) < 3 or len(y) < 3:
            continue
        auc, rb = auc_rank_biserial(x, y)
        rows.append(
            {
                "dataset": dataset,
                "comparison": f"{group_col}: {positive} vs {negative}",
                "signature": score,
                "n_positive": len(x),
                "n_negative": len(y),
                "median_positive": float(np.median(x)),
                "median_negative": float(np.median(y)),
                "mean_positive": float(np.mean(x)),
                "mean_negative": float(np.mean(y)),
                "delta_mean_positive_minus_negative": float(np.mean(x) - np.mean(y)),
                "auc_positive_greater": auc,
                "rank_biserial": rb,
                "perm_p": perm_pvalue(x, y),
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out["fdr_within_dataset"] = bh_fdr(out["perm_p"])
    return out


def logrank(time: np.ndarray, event: np.ndarray, group: np.ndarray) -> tuple[float, float]:
    df = pd.DataFrame({"time": time, "event": event, "group": group}).dropna()
    df = df[df["time"] > 0]
    if df["group"].nunique() != 2 or df["event"].sum() < 3:
        return float("nan"), float("nan")
    observed_minus_expected = 0.0
    variance = 0.0
    for t in sorted(df.loc[df["event"] == 1, "time"].unique()):
        at_risk = df[df["time"] >= t]
        events = df[(df["time"] == t) & (df["event"] == 1)]
        n = len(at_risk)
        if n <= 1:
            continue
        n1 = int((at_risk["group"] == 1).sum())
        d = len(events)
        d1 = int((events["group"] == 1).sum())
        expected = d * n1 / n
        var = (n1 * (n - n1) * d * (n - d)) / (n * n * (n - 1))
        observed_minus_expected += d1 - expected
        variance += var
    if variance <= 0:
        return float("nan"), float("nan")
    chi2 = observed_minus_expected**2 / variance
    p = math.erfc(math.sqrt(chi2 / 2))
    return float(chi2), float(p)


def median_split_survival(scores: pd.DataFrame, meta: pd.DataFrame, time_col: str, event_col: str, dataset: str) -> pd.DataFrame:
    rows = []
    for score in scores.columns:
        joined = meta[[time_col, event_col]].join(scores[[score]], how="inner").dropna()
        if len(joined) < 10:
            continue
        high = (joined[score] >= joined[score].median()).astype(int).to_numpy()
        chi2, p = logrank(joined[time_col].astype(float).to_numpy(), joined[event_col].astype(float).to_numpy(), high)
        rows.append(
            {
                "dataset": dataset,
                "endpoint": time_col.replace(" (month)", ""),
                "signature": score,
                "n": len(joined),
                "events": int(joined[event_col].sum()),
                "median_cutoff": float(joined[score].median()),
                "median_time_high": float(joined.loc[high == 1, time_col].median()),
                "median_time_low": float(joined.loc[high == 0, time_col].median()),
                "logrank_chi2": chi2,
                "logrank_p": p,
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out["fdr_within_dataset"] = bh_fdr(out["logrank_p"].fillna(1))
    return out


def spearman_against(scores: pd.DataFrame, meta: pd.DataFrame, target_col: str, dataset: str) -> pd.DataFrame:
    rows = []
    target = pd.to_numeric(meta[target_col], errors="coerce")
    for score in scores.columns:
        joined = pd.concat([target, scores[score]], axis=1, join="inner").dropna()
        joined.columns = [target_col, score]
        if len(joined) < 10:
            continue
        rho = joined[target_col].rank().corr(joined[score].rank())
        rows.append({"dataset": dataset, "target": target_col, "signature": score, "n": len(joined), "spearman_rho": rho})
    return pd.DataFrame(rows)


def analyze_gse159067() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    meta = parse_geo_matrix_metadata(DATA / "GSE159067_series_matrix.txt.gz")
    meta = meta.rename(columns={"description": "sample_description"})
    meta.index = meta["sample_description"]
    for col in ["os (month)", "os (event)", "pfs (month)", "pfs (event)", "hot phenotype"]:
        meta[col] = pd.to_numeric(meta[col], errors="coerce")
    expr = pd.read_csv(DATA / "GSE159067_IHN_log2cpm_data.txt.gz", sep="\t", index_col=0)
    expr = expr.loc[:, [c for c in expr.columns if c in meta.index]]
    scores, presence = score_signatures(expr)
    scores = scores.loc[meta.index.intersection(scores.index)]

    meta["orr_group"] = meta["best response on immunotherapy (recist)"].map(
        lambda x: "ORR" if x in {"CR", "PR"} else ("NON_ORR" if x in {"SD", "PD"} else np.nan)
    )
    meta["disease_control_group"] = meta["best response on immunotherapy (recist)"].map(
        lambda x: "DCR" if x in {"CR", "PR", "SD"} else ("PD" if x == "PD" else np.nan)
    )
    tests = pd.concat(
        [
            compare_groups(scores, meta, "orr_group", "ORR", "NON_ORR", "GSE159067"),
            compare_groups(scores, meta, "disease_control_group", "DCR", "PD", "GSE159067"),
            compare_groups(scores, meta, "hot score", "HOT", "COLD", "GSE159067"),
        ],
        ignore_index=True,
    )
    surv = pd.concat(
        [
            median_split_survival(scores, meta, "os (month)", "os (event)", "GSE159067"),
            median_split_survival(scores, meta, "pfs (month)", "pfs (event)", "GSE159067"),
        ],
        ignore_index=True,
    )
    corr = spearman_against(scores, meta, "hot phenotype", "GSE159067")
    qc = pd.DataFrame(
        [
            {
                "dataset": "GSE159067",
                "samples_with_expression_and_metadata": len(scores),
                "n_genes_or_targets": expr.shape[0],
                "n_larynx": int((meta["site"] == "Larynx").sum()),
                "response_counts": meta["best response on immunotherapy (recist)"].value_counts(dropna=False).to_dict(),
                "hot_score_counts": meta["hot score"].value_counts(dropna=False).to_dict(),
            }
        ]
    )
    return presence, tests, surv, corr, qc


def load_gse226_compartment(compartment: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    path = DATA / f"GSE226134_{compartment}_10__norm.xlsx"
    props = pd.read_excel(path, sheet_name="SegmentProperties")
    counts = pd.read_excel(path, sheet_name="TargetCountMatrix")
    target_props = pd.read_excel(path, sheet_name="TargetProperties")
    symbol_map = dict(zip(target_props["TargetName"].astype(str), target_props["HUGOSymbol"].astype(str)))
    counts["gene"] = counts["TargetName"].astype(str).map(symbol_map).fillna(counts["TargetName"].astype(str)).str.upper()
    expr = counts.drop(columns=["TargetName"]).set_index("gene")
    expr = expr.groupby(expr.index).mean()
    props = props.set_index("SegmentDisplayName")
    expr = expr.loc[:, [c for c in expr.columns if c in props.index]]
    props = props.loc[expr.columns]
    return expr, props


def analyze_gse226_cd45() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    expr, meta = load_gse226_compartment("CD45")
    scores, presence = score_signatures(expr)
    # TargetCountMatrix is gene x segment; scores index is segment names.
    scores = scores.loc[meta.index.intersection(scores.index)]
    pre_index = meta.index[meta["biopsy_timepoint"] == "pre"]
    scores_pre = scores.loc[scores.index.intersection(pre_index)]
    meta_pre = meta.loc[scores_pre.index]
    tests = pd.concat(
        [
            compare_groups(scores_pre, meta_pre, "RESPONSE", "YES", "NO", "GSE226134_CD45_pre"),
            compare_groups(scores_pre, meta_pre, "DISEASE_CONTROL", "YES", "NO", "GSE226134_CD45_pre"),
            compare_groups(scores_pre, meta_pre, "CLINICAL_BENEFIT", "YES", "NO", "GSE226134_CD45_pre"),
        ],
        ignore_index=True,
    )
    qc = pd.DataFrame(
        [
            {
                "dataset": "GSE226134_CD45",
                "segments_with_expression_and_metadata": len(scores),
                "pre_segments_used_for_response_tests": len(scores_pre),
                "n_pre_segments": int((meta["biopsy_timepoint"] == "pre").sum()),
                "n_post_segments": int((meta["biopsy_timepoint"] == "post").sum()),
                "n_genes_or_targets": expr.shape[0],
                "bor_counts": meta["BOR_TO_Itx"].value_counts(dropna=False).to_dict(),
                "response_counts": meta["RESPONSE"].value_counts(dropna=False).to_dict(),
            }
        ]
    )
    return presence, tests, qc


def main() -> None:
    g159_presence, g159_tests, g159_surv, g159_corr, g159_qc = analyze_gse159067()
    g226_presence, g226_tests, g226_qc = analyze_gse226_cd45()

    presence = pd.concat(
        [
            g159_presence.assign(dataset="GSE159067"),
            g226_presence.assign(dataset="GSE226134_CD45"),
        ],
        ignore_index=True,
    )
    tests = pd.concat([g159_tests, g226_tests], ignore_index=True)
    qc = pd.concat([g159_qc, g226_qc], ignore_index=True)

    presence.to_csv(RESULTS / "signature_gene_presence.csv", index=False)
    tests.to_csv(RESULTS / "signature_response_tests.csv", index=False)
    g159_surv.to_csv(RESULTS / "gse159067_signature_survival_logrank.csv", index=False)
    g159_corr.to_csv(RESULTS / "gse159067_signature_hot_phenotype_correlations.csv", index=False)
    qc.to_csv(RESULTS / "dataset_qc_summary.csv", index=False)

    top_tests = tests.sort_values(["perm_p", "dataset"]).head(12)
    top_surv = g159_surv.sort_values("logrank_p").head(8)
    top_corr = g159_corr.reindex(g159_corr["spearman_rho"].abs().sort_values(ascending=False).index).head(8)

    md = [
        "# HNSCC immunotherapy feasibility smoke test",
        "",
        "## Data used",
        "",
        "- GSE159067: pretreatment targeted RNA profiling in 102 PD-1/PD-L1-treated advanced HNSCC samples with RECIST, OS and PFS metadata.",
        "- GSE226134 CD45 compartment: GeoMx spatial WTA expression in HNSCC anti-PD-1 cohort, using CD45/leukocyte compartment expression and response annotations.",
        "",
        "## Dataset QC",
        "",
        to_md_table(qc),
        "",
        "## Signature gene coverage",
        "",
        to_md_table(presence),
        "",
        "## Strongest response-associated smoke-test signals",
        "",
        to_md_table(top_tests),
        "",
        "## GSE159067 survival median-split checks",
        "",
        to_md_table(top_surv),
        "",
        "## GSE159067 correlations with published HOT phenotype",
        "",
        to_md_table(top_corr),
        "",
        "## Interpretation",
        "",
        "- Treat these as direction-finding checks, not a final multivariable biomarker model.",
        "- The most投稿-relevant path is to connect GSE290927-derived inflammation/ECM axes to real ICI response cohorts, then add spatial compartment evidence from GSE226134 and single-cell on-treatment dynamics from GSE301741.",
    ]
    (RESULTS / "feasibility_smoke_test_summary.md").write_text("\n".join(md), encoding="utf-8")

    print("Wrote:")
    for p in [
        "signature_gene_presence.csv",
        "signature_response_tests.csv",
        "gse159067_signature_survival_logrank.csv",
        "gse159067_signature_hot_phenotype_correlations.csv",
        "dataset_qc_summary.csv",
        "feasibility_smoke_test_summary.md",
    ]:
        print(RESULTS / p)


if __name__ == "__main__":
    main()
