from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[0]
DATA_DIR = ROOT / "data"
RESULT_DIR = ROOT / "results" / "project_stepwise"
SOURCE_DIR = ROOT / "figure_source_tables" / "gse226134_step3"

sys.path.insert(0, str(SCRIPT_DIR))
from run_feasibility_analysis import SIGNATURES  # noqa: E402


COMPARTMENTS = ("CK", "CD45", "CD68")
ENDPOINTS = ("RESPONSE", "DISEASE_CONTROL", "CLINICAL_BENEFIT")
BASE_SIGNATURES = (
    "ifn_mhc_ii_antigen_presentation",
    "t_cell_cytotoxic_inflamed",
    "ecm_fibroblast_remodeling",
    "gse226_cd45_published_six_gene",
    "gse226_cd45_ecm_resistance_core",
)
FOCUS_SIGNATURES = (
    "ifn_mhc_ii_antigen_presentation",
    "t_cell_cytotoxic_inflamed",
    "ecm_fibroblast_remodeling",
    "immune_activation",
    "activation_minus_ecm",
    "activation_minus_cd45_ecm_core",
    "gse226_cd45_published_six_gene",
    "gse226_cd45_ecm_resistance_core",
)
RESISTANCE_SIGNATURES = {
    "ecm_fibroblast_remodeling",
    "gse226_cd45_published_six_gene",
    "gse226_cd45_ecm_resistance_core",
}
LABELS = {
    "ifn_mhc_ii_antigen_presentation": "IFN/MHC-II",
    "t_cell_cytotoxic_inflamed": "T cytotoxic",
    "ecm_fibroblast_remodeling": "ECM/stroma",
    "immune_activation": "Immune activation",
    "activation_minus_ecm": "Activation - ECM",
    "activation_minus_cd45_ecm_core": "Activation - CD45 ECM core",
    "gse226_cd45_published_six_gene": "Published 6-gene resistance",
    "gse226_cd45_ecm_resistance_core": "CD45 ECM resistance core",
}


def stable_seed(*parts: object) -> int:
    token = "|".join(map(str, parts)).encode("utf-8")
    return int(hashlib.sha256(token).hexdigest()[:8], 16)


def spearman_test(x: pd.Series, y: pd.Series) -> tuple[float, float]:
    rho = float(x.rank(method="average").corr(y.rank(method="average")))
    # The p-value is estimated by exact-label permutation for small technical-replicate sets.
    rng = np.random.default_rng(stable_seed("spearman", len(x), round(rho, 8)))
    observed = abs(rho)
    y_rank = y.rank(method="average").to_numpy()
    x_rank = x.rank(method="average").to_numpy()
    permuted = np.vstack([rng.permutation(y_rank) for _ in range(10000)])
    x_centered = x_rank - x_rank.mean()
    y_centered = permuted - permuted.mean(axis=1, keepdims=True)
    denominator = np.sqrt((x_centered**2).sum() * (y_centered**2).sum(axis=1))
    null = (y_centered @ x_centered) / denominator
    p_value = (np.sum(np.abs(null) >= observed - 1e-12) + 1) / (len(null) + 1)
    return rho, float(p_value)


def fisher_exact_2x2(table: np.ndarray) -> tuple[float, float]:
    table = np.asarray(table, dtype=int)
    a, b = table[0]
    c, d = table[1]
    odds_ratio = (a * d) / (b * c) if b * c else (np.inf if a * d else np.nan)
    row1 = a + b
    row2 = c + d
    col1 = a + c
    total = row1 + row2

    def probability(value: int) -> float:
        return math.comb(col1, value) * math.comb(total - col1, row1 - value) / math.comb(total, row1)

    lower = max(0, row1 - (total - col1))
    upper = min(row1, col1)
    observed_p = probability(a)
    p_value = sum(probability(value) for value in range(lower, upper + 1) if probability(value) <= observed_p + 1e-15)
    return float(odds_ratio), float(min(1.0, p_value))


def zscore_rows(expr: pd.DataFrame) -> pd.DataFrame:
    means = expr.mean(axis=1)
    sds = expr.std(axis=1, ddof=0).replace(0, np.nan)
    return expr.sub(means, axis=0).div(sds, axis=0)


def zscore_col(values: pd.Series) -> pd.Series:
    sd = values.std(ddof=0)
    if pd.isna(sd) or sd == 0:
        return pd.Series(np.nan, index=values.index)
    return (values - values.mean()) / sd


def markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No rows._"
    display = frame.copy()
    for column in display.columns:
        display[column] = display[column].map(
            lambda value: f"{value:.4g}" if isinstance(value, (float, np.floating)) and np.isfinite(value) else str(value)
        )
    header = "| " + " | ".join(display.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(display.columns)) + " |"
    rows = ["| " + " | ".join(map(str, row)) + " |" for row in display.to_numpy()]
    return "\n".join([header, separator, *rows])


def load_compartment(compartment: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    path = DATA_DIR / f"GSE226134_{compartment}_10__norm.xlsx"
    props = pd.read_excel(path, sheet_name="SegmentProperties")
    counts = pd.read_excel(path, sheet_name="TargetCountMatrix")
    targets = pd.read_excel(path, sheet_name="TargetProperties")

    symbol_map = dict(zip(targets["TargetName"].astype(str), targets["HUGOSymbol"].astype(str)))
    counts["gene"] = (
        counts["TargetName"].astype(str).map(symbol_map).fillna(counts["TargetName"].astype(str)).str.upper()
    )
    expr = counts.drop(columns=["TargetName"]).set_index("gene").groupby(level=0).mean()
    expr = np.log2(expr.astype(float) + 1.0)
    props = props.set_index("SegmentDisplayName")
    common = [column for column in expr.columns if column in props.index]
    return expr.loc[:, common], props.loc[common]


def score_expression(expr: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    zexpr = zscore_rows(expr)
    scores: dict[str, pd.Series] = {}
    coverage_rows = []
    for signature in BASE_SIGNATURES:
        requested = SIGNATURES[signature]
        present = [gene for gene in requested if gene in zexpr.index]
        coverage_rows.append(
            {
                "signature": signature,
                "label": LABELS[signature],
                "n_requested": len(requested),
                "n_present": len(present),
                "coverage_fraction": len(present) / len(requested),
                "present_genes": ";".join(present),
                "missing_genes": ";".join(gene for gene in requested if gene not in present),
            }
        )
        if present:
            scores[signature] = zexpr.loc[present].mean(axis=0)

    frame = pd.DataFrame(scores)
    for column in tuple(frame.columns):
        frame[f"z__{column}"] = zscore_col(frame[column])
    frame["immune_activation"] = frame[
        ["z__ifn_mhc_ii_antigen_presentation", "z__t_cell_cytotoxic_inflamed"]
    ].mean(axis=1)
    frame["activation_minus_ecm"] = (
        frame["z__ifn_mhc_ii_antigen_presentation"]
        + frame["z__t_cell_cytotoxic_inflamed"]
        - frame["z__ecm_fibroblast_remodeling"]
    ) / 3.0
    frame["activation_minus_cd45_ecm_core"] = (
        frame["z__ifn_mhc_ii_antigen_presentation"]
        + frame["z__t_cell_cytotoxic_inflamed"]
        - frame["z__gse226_cd45_ecm_resistance_core"]
    ) / 3.0
    return frame[list(FOCUS_SIGNATURES)], pd.DataFrame(coverage_rows)


def auc_rank(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    n_positive = int((y == 1).sum())
    n_negative = int((y == 0).sum())
    if n_positive == 0 or n_negative == 0:
        return np.nan
    ranks = pd.Series(score).rank(method="average").to_numpy()
    return float((ranks[y == 1].sum() - n_positive * (n_positive + 1) / 2) / (n_positive * n_negative))


def permutation_auc_p(y: np.ndarray, score: np.ndarray, seed: int, n_perm: int = 10000) -> float:
    rng = np.random.default_rng(seed)
    observed = abs(auc_rank(y, score) - 0.5)
    n_positive = int((y == 1).sum())
    n_negative = int((y == 0).sum())
    ranks = pd.Series(score).rank(method="average").to_numpy()
    random_order = rng.random((n_perm, len(score)))
    positive_index = np.argpartition(random_order, n_positive - 1, axis=1)[:, :n_positive]
    rank_sums = ranks[positive_index].sum(axis=1)
    null_auc = (rank_sums - n_positive * (n_positive + 1) / 2) / (n_positive * n_negative)
    return (np.sum(np.abs(null_auc - 0.5) >= observed - 1e-12) + 1) / (n_perm + 1)


def bootstrap_auc_ci(y: np.ndarray, score: np.ndarray, seed: int, n_boot: int = 5000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    positive = score[y == 1]
    negative = score[y == 0]
    positive_draws = positive[rng.integers(0, len(positive), size=(n_boot, len(positive)))]
    negative_draws = negative[rng.integers(0, len(negative), size=(n_boot, len(negative)))]
    pairwise = positive_draws[:, :, None] - negative_draws[:, None, :]
    estimates = (pairwise > 0).mean(axis=(1, 2)) + 0.5 * (pairwise == 0).mean(axis=(1, 2))
    return tuple(np.quantile(estimates, [0.025, 0.975]))


def check_constant_metadata(meta: pd.DataFrame, group_col: str, columns: tuple[str, ...]) -> None:
    counts = meta.groupby(group_col)[list(columns)].nunique(dropna=False)
    bad = counts.gt(1).any(axis=1)
    if bad.any():
        raise ValueError(f"Inconsistent clinical metadata within {group_col}: {counts.index[bad].tolist()}")


def replicate_reliability(expr_pre: pd.DataFrame, meta_pre: pd.DataFrame, compartment: str) -> pd.DataFrame:
    segment_scores, _ = score_expression(expr_pre)
    segment_scores = segment_scores.join(meta_pre[["SlideName", "spot"]])
    rows = []
    for signature in FOCUS_SIGNATURES:
        wide = segment_scores.pivot_table(index="spot", columns="SlideName", values=signature, aggfunc="mean")
        wide = wide.dropna()
        rho, p_value = (np.nan, np.nan)
        if len(wide) >= 3:
            rho, p_value = spearman_test(wide.iloc[:, 0], wide.iloc[:, 1])
        rows.append(
            {
                "compartment": compartment,
                "signature": signature,
                "label": LABELS[signature],
                "n_duplicate_spots": len(wide),
                "spearman_rho": rho,
                "spearman_p": p_value,
            }
        )
    return pd.DataFrame(rows)


def aggregate_pre_spots(
    expr: pd.DataFrame, meta: pd.DataFrame, compartment: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    keep = meta["biopsy_timepoint"].eq("pre")
    expr_pre = expr.loc[:, keep]
    meta_pre = meta.loc[keep].copy()
    check_constant_metadata(meta_pre, "spot", ENDPOINTS + ("BOR_TO_Itx", "PRIMARY_SITE"))

    spot_expr = expr_pre.T.groupby(meta_pre["spot"]).mean().T
    spot_scores, coverage = score_expression(spot_expr)
    clinical_columns = [
        "RESPONSE",
        "DISEASE_CONTROL",
        "CLINICAL_BENEFIT",
        "BOR_TO_Itx",
        "PRIMARY_SITE",
        "OS_months",
        "PFS_months",
        "FIRST_Itx",
    ]
    spot_meta = meta_pre.groupby("spot")[clinical_columns].first()
    spot_scores = spot_scores.join(spot_meta)
    spot_scores.insert(0, "spot", spot_scores.index.astype(int))
    spot_scores.insert(1, "compartment", compartment)
    coverage.insert(0, "compartment", compartment)
    return spot_scores.reset_index(drop=True), coverage, replicate_reliability(expr_pre, meta_pre, compartment)


def response_tests(scores: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for compartment, comp_df in scores.groupby("compartment"):
        for endpoint in ENDPOINTS:
            y = comp_df[endpoint].map({"NO": 0, "YES": 1})
            for signature in FOCUS_SIGNATURES:
                valid = y.notna() & comp_df[signature].notna()
                yv = y.loc[valid].astype(int).to_numpy()
                sv = comp_df.loc[valid, signature].astype(float).to_numpy()
                if len(np.unique(yv)) != 2:
                    continue
                raw_auc = auc_rank(yv, sv)
                ci_low, ci_high = bootstrap_auc_ci(
                    yv, sv, stable_seed(compartment, endpoint, signature, "bootstrap")
                )
                p_value = permutation_auc_p(yv, sv, stable_seed(compartment, endpoint, signature, "permutation"))
                positive = sv[yv == 1]
                negative = sv[yv == 0]
                expected_auc = 1 - raw_auc if signature in RESISTANCE_SIGNATURES else raw_auc
                rows.append(
                    {
                        "compartment": compartment,
                        "endpoint": endpoint,
                        "signature": signature,
                        "label": LABELS[signature],
                        "n_positive": len(positive),
                        "n_negative": len(negative),
                        "raw_auc_higher_score_predicts_positive": raw_auc,
                        "raw_auc_ci_low": ci_low,
                        "raw_auc_ci_high": ci_high,
                        "expected_direction_auc": expected_auc,
                        "discrimination_auc": max(raw_auc, 1 - raw_auc),
                        "mean_positive": float(np.mean(positive)),
                        "mean_negative": float(np.mean(negative)),
                        "delta_mean_positive_minus_negative": float(np.mean(positive) - np.mean(negative)),
                        "permutation_p_two_sided": p_value,
                        "observed_direction": "higher in positive" if raw_auc >= 0.5 else "higher in negative",
                    }
                )
    result = pd.DataFrame(rows)
    result["fdr_all_tests"] = np.nan
    if not result.empty:
        order = np.argsort(result["permutation_p_two_sided"].to_numpy())
        p_values = result["permutation_p_two_sided"].to_numpy()
        adjusted = np.empty(len(result), dtype=float)
        running = 1.0
        for rank_index in range(len(result) - 1, -1, -1):
            row_index = order[rank_index]
            running = min(running, p_values[row_index] * len(result) / (rank_index + 1))
            adjusted[row_index] = running
        result["fdr_all_tests"] = adjusted
    return result


def quadrant_analysis(scores: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    state_rows = []
    contrast_rows = []
    state_order = (
        "Immune-low / ECM-low",
        "Immune-low / ECM-high",
        "Immune-high / ECM-low",
        "Immune-high / ECM-high",
    )
    for compartment, comp_df in scores.groupby("compartment"):
        work = comp_df.copy()
        immune_cut = work["immune_activation"].median()
        ecm_cut = work["ecm_fibroblast_remodeling"].median()
        work["immune_state"] = np.where(work["immune_activation"] >= immune_cut, "Immune-high", "Immune-low")
        work["ecm_state"] = np.where(work["ecm_fibroblast_remodeling"] >= ecm_cut, "ECM-high", "ECM-low")
        work["state"] = work["immune_state"] + " / " + work["ecm_state"]
        for endpoint in ENDPOINTS:
            for state in state_order:
                subset = work.loc[work["state"].eq(state), endpoint]
                n_positive = int(subset.eq("YES").sum())
                n_total = int(subset.notna().sum())
                state_rows.append(
                    {
                        "compartment": compartment,
                        "endpoint": endpoint,
                        "state": state,
                        "n_positive": n_positive,
                        "n_total": n_total,
                        "positive_rate": n_positive / n_total if n_total else np.nan,
                        "immune_cutoff": immune_cut,
                        "ecm_cutoff": ecm_cut,
                    }
                )

            immune_high = work.loc[work["immune_state"].eq("Immune-high")]
            table = pd.crosstab(immune_high["ecm_state"], immune_high[endpoint]).reindex(
                index=["ECM-low", "ECM-high"], columns=["NO", "YES"], fill_value=0
            )
            odds_ratio, p_value = fisher_exact_2x2(table.to_numpy())
            low_n = int(table.loc["ECM-low"].sum())
            high_n = int(table.loc["ECM-high"].sum())
            low_rate = table.loc["ECM-low", "YES"] / low_n if low_n else np.nan
            high_rate = table.loc["ECM-high", "YES"] / high_n if high_n else np.nan
            contrast_rows.append(
                {
                    "compartment": compartment,
                    "endpoint": endpoint,
                    "immune_high_ecm_low_n": low_n,
                    "immune_high_ecm_low_positive_rate": low_rate,
                    "immune_high_ecm_high_n": high_n,
                    "immune_high_ecm_high_positive_rate": high_rate,
                    "risk_difference_ecm_low_minus_high": low_rate - high_rate,
                    "odds_ratio_ecm_low_vs_high": odds_ratio,
                    "fisher_p": p_value,
                }
            )
    return pd.DataFrame(state_rows), pd.DataFrame(contrast_rows)


def score_auc_deltas(tests: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (compartment, endpoint), group in tests.groupby(["compartment", "endpoint"]):
        by_signature = group.set_index("signature")
        if {"immune_activation", "activation_minus_ecm"}.issubset(by_signature.index):
            rows.append(
                {
                    "compartment": compartment,
                    "endpoint": endpoint,
                    "immune_activation_auc": by_signature.loc[
                        "immune_activation", "raw_auc_higher_score_predicts_positive"
                    ],
                    "activation_minus_ecm_auc": by_signature.loc[
                        "activation_minus_ecm", "raw_auc_higher_score_predicts_positive"
                    ],
                    "delta_auc_activation_minus_ecm": by_signature.loc[
                        "activation_minus_ecm", "raw_auc_higher_score_predicts_positive"
                    ]
                    - by_signature.loc["immune_activation", "raw_auc_higher_score_predicts_positive"],
                    "activation_minus_cd45_ecm_auc": by_signature.loc[
                        "activation_minus_cd45_ecm_core", "raw_auc_higher_score_predicts_positive"
                    ],
                    "delta_auc_activation_minus_cd45_ecm": by_signature.loc[
                        "activation_minus_cd45_ecm_core", "raw_auc_higher_score_predicts_positive"
                    ]
                    - by_signature.loc["immune_activation", "raw_auc_higher_score_predicts_positive"],
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)

    score_frames = []
    coverage_frames = []
    reliability_frames = []
    qc_rows = []
    for compartment in COMPARTMENTS:
        expr, meta = load_compartment(compartment)
        spot_scores, coverage, reliability = aggregate_pre_spots(expr, meta, compartment)
        score_frames.append(spot_scores)
        coverage_frames.append(coverage)
        reliability_frames.append(reliability)
        qc_rows.append(
            {
                "compartment": compartment,
                "segments_total": len(meta),
                "segments_pre": int(meta["biopsy_timepoint"].eq("pre").sum()),
                "unique_pre_spots": spot_scores["spot"].nunique(),
                "pre_spots_with_duplicate_cores": int(
                    (meta.loc[meta["biopsy_timepoint"].eq("pre"), "spot"].value_counts() >= 2).sum()
                ),
                "response_yes": int(spot_scores["RESPONSE"].eq("YES").sum()),
                "response_no": int(spot_scores["RESPONSE"].eq("NO").sum()),
                "clinical_benefit_yes": int(spot_scores["CLINICAL_BENEFIT"].eq("YES").sum()),
                "clinical_benefit_no": int(spot_scores["CLINICAL_BENEFIT"].eq("NO").sum()),
            }
        )

    scores = pd.concat(score_frames, ignore_index=True)
    coverage = pd.concat(coverage_frames, ignore_index=True)
    reliability = pd.concat(reliability_frames, ignore_index=True)
    qc = pd.DataFrame(qc_rows)
    tests = response_tests(scores)
    quadrants, quadrant_contrasts = quadrant_analysis(scores)
    auc_deltas = score_auc_deltas(tests)

    scores.to_csv(SOURCE_DIR / "S00_GSE226134_pre_spot_scores_with_clinical.csv", index=False)
    qc.to_csv(SOURCE_DIR / "S01_GSE226134_patient_level_qc.csv", index=False)
    coverage.to_csv(SOURCE_DIR / "S02_GSE226134_signature_gene_coverage.csv", index=False)
    reliability.to_csv(SOURCE_DIR / "S03_GSE226134_technical_replicate_reliability.csv", index=False)
    tests.to_csv(SOURCE_DIR / "S04_GSE226134_patient_level_response_tests.csv", index=False)
    quadrants.to_csv(SOURCE_DIR / "S05_GSE226134_immune_ecm_quadrants.csv", index=False)
    quadrant_contrasts.to_csv(SOURCE_DIR / "S06_GSE226134_immune_high_ecm_contrasts.csv", index=False)
    auc_deltas.to_csv(SOURCE_DIR / "S07_GSE226134_auc_deltas.csv", index=False)

    tests.to_csv(RESULT_DIR / "step3_gse226134_patient_level_response_tests.csv", index=False)
    quadrant_contrasts.to_csv(RESULT_DIR / "step3_gse226134_immune_ecm_decoupling_tests.csv", index=False)
    auc_deltas.to_csv(RESULT_DIR / "step3_gse226134_patient_level_auc_deltas.csv", index=False)

    focus = tests.loc[
        tests["signature"].isin(
            [
                "immune_activation",
                "ecm_fibroblast_remodeling",
                "activation_minus_ecm",
                "gse226_cd45_ecm_resistance_core",
            ]
        )
    ].sort_values("permutation_p_two_sided")
    summary_lines = [
        "# GSE226134 Step 3 patient-level spatial analysis",
        "",
        "- Q3-normalized counts were transformed as log2(x + 1).",
        "- Two non-adjacent TMA cores were treated as technical replicates and averaged by spot before outcome testing.",
        "- All response analyses use pre-treatment spots only.",
        "- Signature gene membership was fixed before outcome analysis.",
        "",
        "## Patient-level QC",
        "",
        markdown_table(qc),
        "",
        "## Focused outcome tests",
        "",
        markdown_table(focus.head(24)),
        "",
        "## Immune-high ECM contrast",
        "",
        markdown_table(quadrant_contrasts),
        "",
        "## Interpretation guardrail",
        "",
        "GSE226134 is a spatial-compartment interpretation cohort. Its fitted six-gene model was developed in the same cohort, so this reanalysis does not treat that reported AUC as independent validation. The locked Activation - ECM score is interpreted directionally and compared with immune activation alone.",
    ]
    (RESULT_DIR / "step3_gse226134_patient_level_analysis_report.md").write_text(
        "\n".join(summary_lines), encoding="utf-8"
    )
    print(f"Wrote patient-level GSE226134 outputs to {SOURCE_DIR}")


if __name__ == "__main__":
    main()
