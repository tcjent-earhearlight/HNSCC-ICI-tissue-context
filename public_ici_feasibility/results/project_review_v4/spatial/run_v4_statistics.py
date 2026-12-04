#!/usr/bin/env python3
"""Standalone, patient-level GSE259280 reanalysis; never import legacy scripts."""

import hashlib
import json
import platform
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import scipy
from scipy.stats import mannwhitneyu, norm, rankdata, wilcoxon
from sklearn.metrics import roc_auc_score, roc_curve

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
DATA = ROOT / "data" / "GSE259280"
N_BOOT = 5000
N_PERM = 10000
SEED = 20261007
SIGNATURES = {
    "AP3": ["HLA-DR", "Beta-2-microglobulin", "PD-L1"],
    "AP2": ["HLA-DR", "Beta-2-microglobulin"],
    "cytotoxic": ["CD8", "GZMA", "GZMB"],
    "barrier": ["Fibronectin", "SMA", "FAP-alpha"],
    "HLA_DR": ["HLA-DR"],
    "B2M": ["Beta-2-microglobulin"],
    "PD_L1": ["PD-L1"],
}
MARKERS = ["PanCk", "CD45", "HLA-DR", "Beta-2-microglobulin", "PD-L1",
           "CD8", "GZMA", "GZMB", "Fibronectin", "SMA", "FAP-alpha"]
NS = {"g": "http://www.ncbi.nlm.nih.gov/geo/info/MINiML"}


def save_csv(frame, name):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, float_format="%.12g")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protected_files():
    paths = list(DATA.rglob("*"))
    for folder in ["results/gse259280_spatial_protein", "results/gse259280_freeze_checks",
                   "figures_gse259280_spatial_protein", "figures_gse259280_freeze_checks",
                   "manuscript_figures/Figure3_GSE259280_spatial_compartment_axis"]:
        paths.extend((ROOT / folder).rglob("*"))
    paths.extend(ROOT / "scripts" / name for name in [
        "run_gse259280_spatial_protein_validation.py",
        "run_gse217640_spatial_protein_validation.py", "run_gse259280_freeze_checks.py"])
    return {str(p.relative_to(ROOT)): sha256(p) for p in sorted(set(paths)) if p.is_file()}


def bh(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adjusted = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    result = np.empty(len(p))
    result[order] = np.minimum(adjusted, 1)
    return result


def load_data():
    root = ET.parse(DATA / "miniml/GSE259280_family.xml").getroot()
    rows = []
    for sample in root.findall("g:Sample", NS):
        row = {"gsm": sample.findtext("g:Accession", namespaces=NS),
               "roi_title": sample.findtext("g:Title", namespaces=NS)}
        row.update({x.attrib["tag"]: (x.text or "").strip()
                    for x in sample.findall(".//g:Characteristics", NS)})
        tokens = row["roi_title"].split(" | ")
        assert len(tokens) == 3
        row["patient"] = tokens[0]
        row["compartment"] = {"TUMOUR": "Tumour", "TME": "TME"}[tokens[-1].upper()]
        assert row["bestresponse"] in {"CR", "PR", "SD", "PD"}
        row["ORR"] = int(row["bestresponse"] in {"CR", "PR"})
        row["DCR"] = int(row["bestresponse"] in {"CR", "PR", "SD"})
        rows.append(row)
    meta = pd.DataFrame(rows)
    assert meta["roi_title"].is_unique and meta["gsm"].is_unique
    assert meta.groupby("patient")[["bestresponse", "pathway", "ORR", "DCR"]].nunique().max().max() == 1
    matrix = pd.read_csv(DATA / "GSE259280_norm_QC.csv.gz")
    matrix = matrix.drop(columns=[c for c in matrix if c.startswith("Unnamed")])
    assert matrix["Target"].is_unique
    expr = matrix.set_index("Target").T.astype(float)
    expr.index.name = "roi_title"
    assert set(expr.index) == set(meta.roi_title)
    assert np.isfinite(expr.to_numpy()).all()
    assert set(MARKERS).issubset(expr.columns)
    roi = expr.reset_index().merge(meta, on="roi_title", validate="one_to_one")
    assert len(roi) == 375 and roi.patient.nunique() == 34 and len(expr.columns) == 77
    assert roi[["roi_qc", "slide_tissue_qc"]].eq("TRUE").all().all()
    patient = roi.groupby(["patient", "compartment"], as_index=False).agg(
        **{m: (m, "median") for m in expr.columns},
        best_response=("bestresponse", "first"), pathway=("pathway", "first"),
        ORR=("ORR", "first"), DCR=("DCR", "first"), n_roi=("gsm", "size"))
    score_parts, standardization = [], []
    for comp, group in patient.groupby("compartment", sort=True):
        group = group.copy()
        for marker in MARKERS:
            mean, sd = group[marker].mean(), group[marker].std(ddof=1)
            assert sd > 0
            group["z_" + marker] = (group[marker] - mean) / sd
            standardization.append({"compartment": comp, "marker": marker,
                                    "n": len(group), "mean": mean, "sd_ddof1": sd})
        for score, members in SIGNATURES.items():
            group[score] = group[["z_" + m for m in members]].mean(axis=1)
        score_parts.append(group)
    scored = pd.concat(score_parts, ignore_index=True)
    t = scored.loc[scored.compartment.eq("Tumour")].set_index("patient")
    e = scored.loc[scored.compartment.eq("TME")].set_index("patient")
    ids = sorted(t.index.intersection(e.index), key=lambda x: int(x.removeprefix("P").rstrip("*")))
    assert len(ids) == 33 and len(t) == 33 and len(e) == 34
    cross = t.loc[ids, ["best_response", "pathway", "ORR", "DCR"]].copy()
    for comp, frame in [("Tumour", t), ("TME", e)]:
        for score in SIGNATURES:
            cross[comp + "_" + score] = frame.loc[ids, score]
    cross["spatial_AP3"] = cross.Tumour_AP3 + cross.TME_cytotoxic - cross.TME_barrier
    cross["spatial_AP2"] = cross.Tumour_AP2 + cross.TME_cytotoxic - cross.TME_barrier
    scale = {"matrix_min": float(expr.min().min()), "matrix_max": float(expr.max().max()),
             "matrix_median": float(np.median(expr)), "n_markers": len(expr.columns),
             "additional_log_transform": False,
             "metadata_data_processing": sorted({(x.text or "").strip() for x in root.findall(".//g:Data-Processing", NS)}),
             "scale_label": "Deposited normalized expression (published log2-CPM/RUV4 workflow)",
             "exact_file_normalization_recipe_reproduced": False,
             "zero_roi_coordinates": int(((meta["roi.x.coordinate"] == "0") & (meta["roi.y.coordinate"] == "0")).sum())}
    return roi, patient, scored, cross.reset_index(), standardization, scale


def bootstrap_auc(y, scores, seed):
    y, scores = np.asarray(y, int), np.asarray(scores, float)
    positive, negative = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    assert len(positive) > 1 and len(negative) > 1
    rng = np.random.default_rng(seed)
    ip = rng.integers(len(positive), size=(N_BOOT, len(positive)))
    im = rng.integers(len(negative), size=(N_BOOT, len(negative)))
    observed, boot, kernels = [], [], []
    for values in scores.T:
        kernel = ((values[positive, None] > values[negative]).astype(float)
                  + .5 * (values[positive, None] == values[negative]))
        observed.append(kernel.mean())
        boot.append(kernel[ip[:, :, None], im[:, None, :]].mean(axis=(1, 2)))
        kernels.append(kernel)
        assert np.isclose(kernel.mean(), roc_auc_score(y, values))
    return np.asarray(observed), np.asarray(boot).T, kernels


def label_permutations(y, scores, seed):
    y, scores = np.asarray(y, int), np.asarray(scores, float)
    rng = np.random.default_rng(seed)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    labels = np.stack([rng.permutation(y) for _ in range(N_PERM)])
    ranks = rankdata(scores, axis=0, method="average")
    return (labels @ ranks - n1 * (n1 + 1) / 2) / (n1 * n0)


def score_specs(frame):
    columns = [comp + "_" + score for comp in ["Tumour", "TME"] for score in SIGNATURES]
    return [c for c in columns + ["spatial_AP3", "spatial_AP2"] if c in frame]


def evaluate(frame, scope, seed):
    rows, deltas, rocs = [], [], []
    specs = score_specs(frame)
    comparisons = [("Tumour_AP3", "spatial_AP3"), ("Tumour_AP2", "spatial_AP3"),
                   ("Tumour_AP2", "Tumour_AP3"), ("Tumour_AP2", "spatial_AP2"),
                   ("spatial_AP2", "spatial_AP3")]
    comparisons += [("TME_" + s, "Tumour_" + s) for s in ["AP3", "AP2", "cytotoxic", "barrier"]]
    comparisons += [("Tumour_AP3", "Tumour_cytotoxic"), ("Tumour_AP3", "Tumour_PD_L1")]
    for endpoint_idx, endpoint in enumerate(["ORR", "DCR"]):
        y, scores = frame[endpoint].to_numpy(int), frame[specs].to_numpy(float)
        observed, boot, kernels = bootstrap_auc(y, scores, seed + endpoint_idx * 100)
        perm = label_permutations(y, scores, seed + endpoint_idx * 100 + 1)
        for k, predictor in enumerate(specs):
            comp, score = predictor.split("_", 1) if not predictor.startswith("spatial") else ("Cross", predictor)
            value = scores[:, k]
            lo, hi = np.quantile(boot[:, k], [.025, .975])
            p = (1 + np.count_nonzero(np.abs(perm[:, k] - .5) >= abs(observed[k] - .5) - 1e-12)) / (N_PERM + 1)
            rows.append({"scope": scope, "endpoint": endpoint, "compartment": comp,
                         "score": score, "predictor": predictor, "n": len(y),
                         "n_positive": int(y.sum()), "n_negative": int((1-y).sum()),
                         "auc": observed[k], "auc_ci_low": lo, "auc_ci_high": hi,
                         "permutation_p": p, "median_positive": np.median(value[y == 1]),
                         "median_negative": np.median(value[y == 0]),
                         "median_difference": np.median(value[y == 1]) - np.median(value[y == 0]),
                         "mann_whitney_two_sided_p": mannwhitneyu(value[y == 1], value[y == 0], alternative="two-sided").pvalue,
                         "rank_biserial_response": 2 * observed[k] - 1,
                         "score_direction": "unflipped; larger score tested against endpoint=1",
                         "n_boot": N_BOOT, "n_perm": N_PERM, "bootstrap_seed": seed + endpoint_idx * 100,
                         "permutation_seed": seed + endpoint_idx * 100 + 1})
            fpr, tpr, thresholds = roc_curve(y, value, drop_intermediate=False)
            rocs.extend({"scope": scope, "endpoint": endpoint, "predictor": predictor,
                         "fpr": f, "tpr": t, "threshold": h, "auc": observed[k], "n": len(y)}
                        for f, t, h in zip(fpr, tpr, thresholds))
        for base, extended in comparisons:
            if base not in specs or extended not in specs:
                continue
            a, b = specs.index(base), specs.index(extended)
            delta = observed[b] - observed[a]
            lo, hi = np.quantile(boot[:, b] - boot[:, a], [.025, .975])
            # DeLong structural components preserve covariance of paired predictors.
            diff_kernel = kernels[b] - kernels[a]
            vp, vn = diff_kernel.mean(axis=1), diff_kernel.mean(axis=0)
            variance = np.var(vp, ddof=1) / len(vp) + np.var(vn, ddof=1) / len(vn)
            delong_p = 2 * norm.sf(abs(delta) / np.sqrt(variance)) if variance > 0 else float(delta == 0)
            null_delta = perm[:, b] - perm[:, a]
            permutation_p = (1 + np.count_nonzero(np.abs(null_delta) >= abs(delta) - 1e-12)) / (N_PERM + 1)
            deltas.append({"scope": scope, "endpoint": endpoint, "base": base, "extended": extended,
                           "comparison_family": "compartment" if base.startswith("TME_") else
                           ("alternative_tumour_score" if extended in {"Tumour_cytotoxic", "Tumour_PD_L1"} else "increment"),
                           "n": len(y), "n_positive": int(y.sum()), "n_negative": int((1-y).sum()),
                           "auc_base": observed[a], "auc_extended": observed[b], "delta_auc": delta,
                           "delta_ci_low": lo, "delta_ci_high": hi, "delong_se": np.sqrt(variance),
                           "delong_p_equal_auc": delong_p,
                           "label_permutation_p_global_no_association": permutation_p,
                           "label_permutation_null": "endpoint independent of both fixed scores, NOT equal-AUC null",
                           "n_boot": N_BOOT, "n_perm": N_PERM})
    return rows, deltas, rocs


def paired_marker_tests(patient, cross):
    t = patient.loc[patient.compartment.eq("Tumour")].set_index("patient").loc[cross.patient]
    e = patient.loc[patient.compartment.eq("TME")].set_index("patient").loc[cross.patient]
    markers = [c for c in patient if c not in {"patient", "compartment", "best_response", "pathway", "ORR", "DCR", "n_roi"}]
    rng = np.random.default_rng(SEED + 5000)
    ix = rng.integers(len(cross), size=(N_BOOT, len(cross)))
    rows, source = [], []
    for marker in markers:
        tv, ev = t[marker].to_numpy(), e[marker].to_numpy()
        d = ev - tv
        test = wilcoxon(d, alternative="two-sided", zero_method="wilcox", method="auto")
        nz = d != 0
        ranks = rankdata(np.abs(d[nz]))
        rbc = np.sum(ranks * np.sign(d[nz])) / ranks.sum() if nz.any() else 0
        lo, hi = np.quantile(np.median(d[ix], axis=1), [.025, .975])
        rows.append({"marker": marker, "n_pairs": len(d), "median_Tumour": np.median(tv),
                     "median_TME": np.median(ev), "median_paired_TME_minus_Tumour": np.median(d),
                     "median_delta_ci_low": lo, "median_delta_ci_high": hi,
                     "wilcoxon_statistic": test.statistic, "wilcoxon_p": test.pvalue,
                     "paired_rank_biserial_TME_minus_Tumour": rbc,
                     "n_TME_higher": int((d > 0).sum()), "n_Tumour_higher": int((d < 0).sum()),
                     "n_equal": int((d == 0).sum()), "direction": "TME > Tumour" if np.median(d) > 0 else "Tumour > TME",
                     "prespecified_display_marker": marker in MARKERS,
                     "scale": "deposited normalized expression; no additional transform",
                     "n_boot": N_BOOT})
        source.extend({"patient": pid, "marker": marker, "Tumour": a, "TME": b,
                       "TME_minus_Tumour": b - a} for pid, a, b in zip(cross.patient, tv, ev))
    result = pd.DataFrame(rows)
    result["bh_q_all_77"] = bh(result.wilcoxon_p)
    sel = result.prespecified_display_marker
    result.loc[sel, "bh_q_prespecified_11"] = bh(result.loc[sel, "wilcoxon_p"])
    return result, pd.DataFrame(source)


def reconcile(scored, cross):
    old = pd.read_csv(ROOT / "results/gse259280_spatial_protein/S02_patient_compartment_scores.csv")
    merged = scored.merge(old, on=["patient", "compartment"], suffixes=("_new", "_old"), validate="one_to_one")
    rows = []
    for new, legacy in [("AP3", "antigen_presentation"), ("cytotoxic_new", "cytotoxic_old"), ("barrier", "stromal_barrier")]:
        diff = np.max(np.abs(merged[new] - merged[legacy]))
        assert diff < 1e-10
        rows.append({"comparison": f"patient-compartment {new} vs {legacy}", "n": len(merged), "max_absolute_difference": diff})
    old_cross = pd.read_csv(ROOT / "results/gse259280_spatial_protein/S03_cross_compartment_scores.csv")
    joined = cross.merge(old_cross, on="patient", validate="one_to_one")
    diff = np.max(np.abs(joined.spatial_AP3 - joined.spatial_activation_exclusion))
    assert diff < 1e-10
    rows.append({"comparison": "spatial_AP3 vs legacy spatial_activation_exclusion", "n": len(joined), "max_absolute_difference": diff})
    return pd.DataFrame(rows)


def main():
    before = protected_files()
    roi, patient, scored, cross, standardization, scale = load_data()
    save_csv(roi, "roi_expression_metadata.csv")
    save_csv(patient, "patient_compartment_expression.csv")
    save_csv(scored, "patient_compartment_scores.csv")
    save_csv(cross, "paired_patient_scores.csv")
    save_csv(pd.DataFrame(standardization), "standardization_parameters.csv")
    coverage = roi.groupby(["patient", "compartment"]).size().unstack(fill_value=0).reset_index()
    coverage = coverage.merge(roi.drop_duplicates("patient")[["patient", "bestresponse", "pathway", "ORR", "DCR"]], on="patient", validate="one_to_one")
    coverage["paired"] = (coverage.Tumour > 0) & (coverage.TME > 0)
    coverage["total_roi"] = coverage.Tumour + coverage.TME
    coverage = coverage.sort_values("patient", key=lambda s: s.str.extract(r"(\d+)", expand=False).astype(int))
    save_csv(coverage, "cohort_coverage.csv")
    all_rows, all_deltas, all_rocs = [], [], []
    frames = [(cross, "paired33", SEED),
              (cross.loc[cross.pathway.eq("Nivolumab")], "nivolumab_paired27", SEED + 1000)]
    for comp in ["Tumour", "TME"]:
        sub = scored.loc[scored.compartment.eq(comp)].copy()
        for score in SIGNATURES:
            sub[comp + "_" + score] = sub[score]
        if comp == "TME":
            frames.append((sub, "TME_all34", SEED + 2000))
            frames.append((sub.loc[sub.pathway.eq("Nivolumab")], "TME_nivolumab28", SEED + 3000))
    for frame, scope, seed in frames:
        print(f"Evaluating {scope}: {len(frame)} patients", flush=True)
        rows, deltas, rocs = evaluate(frame, scope, seed)
        all_rows.extend(rows); all_deltas.extend(deltas); all_rocs.extend(rocs)
    stats = pd.DataFrame(all_rows)
    stats["bh_q_within_scope_all_tests"] = stats.groupby("scope")["permutation_p"].transform(bh)
    main_scores = {comp + "_" + s for comp in ["Tumour", "TME"] for s in ["AP3", "AP2", "cytotoxic", "barrier"]} | {"spatial_AP3"}
    ap_scores = {comp + "_" + s for comp in ["Tumour", "TME"] for s in ["AP3", "AP2", "HLA_DR", "B2M", "PD_L1"]}
    for scope in stats.scope.unique():
        a = stats.scope.eq(scope) & stats.predictor.isin(main_scores)
        b = stats.scope.eq(scope) & stats.predictor.isin(ap_scores)
        stats.loc[a, "bh_q_primary_across_endpoints"] = bh(stats.loc[a, "permutation_p"])
        stats.loc[b, "bh_q_AP_sensitivity_across_endpoints"] = bh(stats.loc[b, "permutation_p"])
        for endpoint in ["ORR", "DCR"]:
            c = a & stats.endpoint.eq(endpoint)
            stats.loc[c, "bh_q_primary_within_endpoint"] = bh(stats.loc[c, "permutation_p"])
    delta = pd.DataFrame(all_deltas)
    delta["bh_q_delong_within_scope_family"] = delta.groupby(["scope", "comparison_family"])["delong_p_equal_auc"].transform(bh)
    save_csv(stats, "stats_auc.csv")
    save_csv(delta, "stats_delta_auc.csv")
    save_csv(delta.loc[delta.comparison_family.eq("compartment")], "stats_paired_compartment_auc_difference.csv")
    save_csv(delta.loc[delta.comparison_family.eq("alternative_tumour_score")], "stats_alternative_tumour_score_comparison.csv")
    table = stats.loc[stats.scope.eq("paired33"), ["compartment", "score", "predictor", "endpoint", "n", "n_positive", "n_negative",
                                                  "auc", "auc_ci_low", "auc_ci_high", "permutation_p", "bh_q_primary_across_endpoints",
                                                  "bh_q_AP_sensitivity_across_endpoints"]]
    save_csv(table, "table_same33_auc.csv")
    save_csv(pd.DataFrame(all_rocs), "roc_coordinates.csv")
    paired, paired_source = paired_marker_tests(patient, cross)
    save_csv(paired, "stats_paired_markers.csv")
    save_csv(paired_source, "paired_marker_expression.csv")
    save_csv(paired.loc[paired.marker.isin(["PanCk", "CD45"])], "stats_compartment_composition.csv")
    save_csv(reconcile(scored, cross), "legacy_reconciliation.csv")
    consistency = []
    for scope in ["paired33", "TME_all34"]:
        for pred in ["TME_cytotoxic", "TME_barrier"]:
            r = stats.loc[stats.scope.eq(scope) & stats.predictor.eq(pred)].set_index("endpoint")
            consistency.append({"scope": scope, "predictor": pred, "ORR_auc": r.loc["ORR", "auc"],
                                "DCR_auc": r.loc["DCR", "auc"], "ORR_median_difference": r.loc["ORR", "median_difference"],
                                "DCR_median_difference": r.loc["DCR", "median_difference"],
                                "same_auc_direction": bool(np.sign(r.loc["ORR", "auc"] - .5) == np.sign(r.loc["DCR", "auc"] - .5)),
                                "same_median_direction": bool(np.sign(r.loc["ORR", "median_difference"]) == np.sign(r.loc["DCR", "median_difference"]))})
    save_csv(pd.DataFrame(consistency), "stats_endpoint_consistency.csv")
    after = protected_files()
    assert before == after, "Protected legacy/input files changed during this run"
    save_csv(pd.DataFrame([{"path": p, "sha256_before": h, "sha256_after": after[p], "unchanged": h == after[p]} for p, h in before.items()]), "protected_file_integrity.csv")
    info = {"seed": SEED, "n_boot": N_BOOT, "n_perm": N_PERM, "python": platform.python_version(),
            "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
            "n_patients": 34, "n_roi": 375, "n_pairs": 33,
            "unpaired_patient": "P52*", "unpaired_response": "CR", "scale_audit": scale,
            "clinical_scope": "retrospective pooled association, not independent hospital validation",
            "script_sha256": sha256(Path(__file__)), "protected_files_unchanged": len(before)}
    (OUT / "run_metadata.json").write_text(json.dumps(info, indent=2) + "\n")
    print(stats.loc[stats.scope.eq("paired33") & stats.predictor.isin(["Tumour_AP3", "Tumour_AP2", "Tumour_PD_L1", "spatial_AP3"]),
                    ["endpoint", "predictor", "auc", "auc_ci_low", "auc_ci_high", "permutation_p", "bh_q_primary_across_endpoints"]].to_string(index=False), flush=True)
    print(delta.loc[delta.scope.eq("paired33"), ["endpoint", "base", "extended", "delta_auc", "delta_ci_low", "delta_ci_high", "delong_p_equal_auc"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
