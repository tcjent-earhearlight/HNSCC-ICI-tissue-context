from __future__ import annotations

import gzip
import math
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "TCGA_HNSC" / "tcga_hnsc_xena"
RESULTS = ROOT / "results" / "tcga_hnsc"
RESULTS.mkdir(parents=True, exist_ok=True)

SIGNATURES = {
    "ifn_mhcii_antigen_presentation": [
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
    "tcell_cytotoxic": ["CD8A", "CD8B", "GZMA", "GZMB", "PRF1", "NKG7", "CCL5", "CXCL9", "CXCL10", "IFNG"],
    "ecm_stromal_exclusion": [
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
    "checkpoint_inhibitory": ["PDCD1", "CD274", "PDCD1LG2", "CTLA4", "LAG3", "TIGIT", "HAVCR2", "IDO1"],
    "antigen_processing": ["B2M", "TAP1", "TAP2", "PSMB8", "PSMB9", "HLA-A", "HLA-B", "HLA-C"],
    "tls_like_bcell": ["MS4A1", "CD79A", "CD79B", "BANK1", "CXCL13", "CCR7", "LAMP3", "CCL19", "CCL21"],
    "leukocyte_control": ["PTPRC", "LST1", "CD3D", "MS4A1", "NKG7", "LYZ"],
}


def bh_fdr(pvals: pd.Series) -> pd.Series:
    p = pvals.astype(float).fillna(1.0).to_numpy()
    order = np.argsort(p)
    out = np.empty_like(p)
    prev = 1.0
    n = len(p)
    for i in range(n - 1, -1, -1):
        idx = order[i]
        val = min(prev, p[idx] * n / (i + 1))
        out[idx] = val
        prev = val
    return pd.Series(out, index=pvals.index)


def zscore_rows(expr: pd.DataFrame) -> pd.DataFrame:
    return expr.sub(expr.mean(axis=1), axis=0).div(expr.std(axis=1, ddof=0).replace(0, np.nan), axis=0)


def load_expr() -> pd.DataFrame:
    expr = pd.read_csv(DATA / "HiSeqV2.gz", sep="\t", index_col=0)
    expr.index = expr.index.astype(str).str.upper()
    expr = expr.groupby(expr.index).mean()
    primary_cols = [c for c in expr.columns if str(c).split("-")[3][:2] == "01"]
    return expr.loc[:, primary_cols]


def load_metadata() -> pd.DataFrame:
    clinical = pd.read_csv(DATA / "HNSC_clinicalMatrix", sep="\t", dtype=str).set_index("sampleID")
    survival = pd.read_csv(DATA / "HNSC_survival.txt", sep="\t", dtype=str).set_index("sample")
    meta = clinical.join(survival, how="left", rsuffix="_surv")
    for col in ["OS", "OS.time", "DSS", "DSS.time", "PFI", "PFI.time", "age_at_initial_pathologic_diagnosis"]:
        if col in meta.columns:
            meta[col] = pd.to_numeric(meta[col], errors="coerce")
    return meta


def score_signatures(expr: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    z = zscore_rows(expr)
    scores = {}
    presence = []
    for name, genes in SIGNATURES.items():
        present = [g for g in genes if g in z.index]
        presence.append(
            {
                "signature": name,
                "n_requested": len(genes),
                "n_present": len(present),
                "present_genes": ";".join(present),
                "missing_genes": ";".join([g for g in genes if g not in z.index]),
            }
        )
        scores[name] = z.loc[present].mean(axis=0)
    score_df = pd.DataFrame(scores)
    score_df["activation_ifn_tcell"] = score_df[["ifn_mhcii_antigen_presentation", "tcell_cytotoxic"]].mean(axis=1)
    score_df["activation_minus_ecm"] = (
        score_df["ifn_mhcii_antigen_presentation"] + score_df["tcell_cytotoxic"] - score_df["ecm_stromal_exclusion"]
    ) / 3
    score_df["activation_minus_leukocyte_control"] = (
        score_df["ifn_mhcii_antigen_presentation"] + score_df["tcell_cytotoxic"] - score_df["leukocyte_control"]
    ) / 3
    return score_df, pd.DataFrame(presence)


def logrank(time: np.ndarray, event: np.ndarray, group: np.ndarray) -> tuple[float, float]:
    df = pd.DataFrame({"time": time, "event": event, "group": group}).dropna()
    df = df[df["time"] > 0]
    if df["group"].nunique() != 2 or df["event"].sum() < 3:
        return float("nan"), float("nan")
    oe = 0.0
    var = 0.0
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
        variance = (n1 * (n - n1) * d * (n - d)) / (n * n * (n - 1))
        oe += d1 - expected
        var += variance
    if var <= 0:
        return float("nan"), float("nan")
    chi2 = oe**2 / var
    return float(chi2), float(math.erfc(math.sqrt(chi2 / 2)))


def median_split_survival(scores: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for endpoint in ["OS", "DSS", "PFI"]:
        time_col = f"{endpoint}.time"
        if endpoint not in meta.columns or time_col not in meta.columns:
            continue
        for score in scores.columns:
            joined = meta[[endpoint, time_col]].join(scores[[score]], how="inner").dropna()
            if len(joined) < 50 or joined[endpoint].sum() < 10:
                continue
            group = (joined[score] >= joined[score].median()).astype(int).to_numpy()
            chi2, p = logrank(joined[time_col].astype(float).to_numpy(), joined[endpoint].astype(float).to_numpy(), group)
            rows.append(
                {
                    "endpoint": endpoint,
                    "signature": score,
                    "n": len(joined),
                    "events": int(joined[endpoint].sum()),
                    "median_time_high": float(joined.loc[group == 1, time_col].median()),
                    "median_time_low": float(joined.loc[group == 0, time_col].median()),
                    "logrank_chi2": chi2,
                    "logrank_p": p,
                }
            )
    out = pd.DataFrame(rows)
    if not out.empty:
        out["fdr"] = bh_fdr(out["logrank_p"])
    return out


def summarize_by_site(scores: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    joined = meta[["anatomic_neoplasm_subdivision", "tumor_tissue_site", "hpv_status_by_p16_testing"]].join(scores, how="inner")
    rows = []
    for site, sub in joined.groupby("anatomic_neoplasm_subdivision", dropna=False):
        if len(sub) < 5:
            continue
        row = {
            "anatomic_neoplasm_subdivision": site if pd.notna(site) and site else "missing",
            "n": len(sub),
            "hpv_p16_positive_n": int((sub["hpv_status_by_p16_testing"].astype(str).str.upper() == "POSITIVE").sum()),
        }
        for score in scores.columns:
            row[f"{score}_median"] = float(sub[score].median())
        rows.append(row)
    return pd.DataFrame(rows).sort_values("n", ascending=False)


def correlations(scores: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for a in scores.columns:
        for b in scores.columns:
            if a >= b:
                continue
            rho = scores[a].rank().corr(scores[b].rank())
            rows.append({"signature_a": a, "signature_b": b, "spearman_rho": float(rho)})
    return pd.DataFrame(rows).sort_values("spearman_rho", ascending=False)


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


def main() -> None:
    expr = load_expr()
    meta = load_metadata()
    common = expr.columns.intersection(meta.index)
    expr = expr[common]
    meta = meta.loc[common]
    scores, presence = score_signatures(expr)

    sample_scores = meta[
        [
            "anatomic_neoplasm_subdivision",
            "tumor_tissue_site",
            "hpv_status_by_p16_testing",
            "clinical_stage",
            "sample_type",
        ]
    ].join(scores, how="inner")
    site = summarize_by_site(scores, meta)
    corr = correlations(scores)
    surv = median_split_survival(scores, meta)

    presence.to_csv(RESULTS / "tcga_hnsc_activation_signature_presence.csv", index=False)
    sample_scores.to_csv(RESULTS / "tcga_hnsc_activation_sample_scores.csv")
    site.to_csv(RESULTS / "tcga_hnsc_activation_by_anatomic_site.csv", index=False)
    corr.to_csv(RESULTS / "tcga_hnsc_activation_correlations.csv", index=False)
    surv.to_csv(RESULTS / "tcga_hnsc_activation_survival.csv", index=False)

    larynx_n = int((meta["anatomic_neoplasm_subdivision"] == "Larynx").sum())
    md = [
        "# TCGA-HNSC activation-exclusion module",
        "",
        "## Scope",
        "",
        f"- Primary tumor samples with expression and metadata: {len(common)}",
        f"- Larynx subset by `anatomic_neoplasm_subdivision`: {larynx_n}",
        "- Role: HNSC biological context and prognosis, not immunotherapy-response validation.",
        "",
        "## Gene coverage",
        "",
        to_md_table(presence),
        "",
        "## Largest anatomic-site groups",
        "",
        to_md_table(site, 12),
        "",
        "## Signature correlations",
        "",
        to_md_table(corr, 15),
        "",
        "## Survival smoke test",
        "",
        to_md_table(surv.sort_values("logrank_p"), 20),
        "",
        "## Interpretation",
        "",
        "- TCGA should be used to position the activation-exclusion state across HNSC and larynx subsets.",
        "- Survival results are exploratory and should not be presented as immunotherapy-response evidence.",
        "- The negative-control score `activation_minus_leukocyte_control` helps test whether the signal is merely leukocyte infiltration.",
    ]
    (RESULTS / "tcga_hnsc_activation_exclusion_summary.md").write_text("\n".join(md), encoding="utf-8")
    print(RESULTS / "tcga_hnsc_activation_exclusion_summary.md")


if __name__ == "__main__":
    main()
