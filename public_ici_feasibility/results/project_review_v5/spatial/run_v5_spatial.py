#!/usr/bin/env python3
"""Targeted retrospective GSE259280 extension. Writes only within this directory."""

import hashlib
import itertools
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm, pearsonr, rankdata, spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests

from firth_core import fit, profile, self_checks

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
V4 = ROOT / "results/project_review_v4/spatial"
DATA = ROOT / "data/GSE259280"
BOOT = 5000
PERM = 10000
SEED = 202610075
CYTO = ["CD8", "GZMA", "GZMB"]
ECM = ["Fibronectin", "SMA", "FAP-alpha"]
MARKERS = CYTO + ECM + ["PanCk", "CD45", "HLA-DR", "Beta-2-microglobulin", "PD-L1"]
SCORES = ["cyto_Tumour", "cyto_TME", "cyto_mean", "cyto_contrast"]


def csv(frame, name):
    pd.DataFrame(frame).to_csv(OUT / name, index=False, float_format="%.12g")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protect():
    paths = [ROOT / r.path for r in pd.read_csv(V4 / "protected_file_integrity.csv").itertuples()]
    paths.extend(p for p in V4.rglob("*") if p.is_file())
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(set(paths))}


def raw_data():
    namespace = {"g": "http://www.ncbi.nlm.nih.gov/geo/info/MINiML"}
    root = ET.parse(DATA / "miniml/GSE259280_family.xml").getroot()
    rows = []
    for sample in root.findall("g:Sample", namespace):
        title = sample.findtext("g:Title", namespaces=namespace)
        ch = {e.attrib["tag"]: (e.text or "").strip() for e in sample.findall(".//g:Characteristics", namespace)}
        parts = title.split(" | ")
        rows.append({"roi_title": title, "patient": parts[0],
                     "compartment": {"TUMOUR": "Tumour", "TME": "TME"}[parts[2].upper()],
                     "best_response": ch["bestresponse"],
                     "ORR": int(ch["bestresponse"] in {"CR", "PR"}),
                     "DCR": int(ch["bestresponse"] in {"CR", "PR", "SD"})})
    metadata = pd.DataFrame(rows)
    matrix = pd.read_csv(DATA / "GSE259280_norm_QC.csv.gz")
    matrix = matrix.drop(columns=[c for c in matrix if c.startswith("Unnamed")]).set_index("Target").T
    matrix.index.name = "roi_title"
    roi = matrix[MARKERS].reset_index().merge(metadata, on="roi_title", validate="one_to_one")
    assert len(roi) == 375 and roi.patient.nunique() == 34
    assert roi.groupby("patient")[["best_response", "ORR", "DCR"]].nunique().max().max() == 1
    complete = roi.groupby("patient").compartment.nunique().eq(2)
    ids = sorted(complete[complete].index, key=lambda s: int(s.strip("P*")))
    assert len(ids) == 33 and set(ids) == set(pd.read_csv(V4 / "paired_patient_scores.csv").patient)
    return roi.loc[roi.patient.isin(ids)], ids


def aggregate(roi, how):
    return roi.groupby(["patient", "compartment"], as_index=False).agg(
        **{m: (m, how) for m in MARKERS}, ORR=("ORR", "first"), DCR=("DCR", "first"),
        best_response=("best_response", "first"), n_roi=("roi_title", "size"))


def build_scores(aggregated, ids):
    long = aggregated.loc[aggregated.patient.isin(ids)].copy()
    assert len(long) == 2 * len(ids)
    params = []
    for m in MARKERS:
        mu, sd = long[m].mean(), long[m].std(ddof=1)
        long["z_" + m] = (long[m] - mu) / sd
        params.append({"marker": m, "pooled_mean": mu, "pooled_sd_ddof1": sd, "n_records": len(long)})
    long["cyto"] = long[["z_" + m for m in CYTO]].mean(axis=1)
    long["barrier"] = long[["z_" + m for m in ECM]].mean(axis=1)
    t = long.loc[long.compartment.eq("Tumour")].set_index("patient").loc[ids]
    m = long.loc[long.compartment.eq("TME")].set_index("patient").loc[ids]
    frame = t[["best_response", "ORR", "DCR"]].copy()
    frame["n_roi_Tumour"], frame["n_roi_TME"] = t.n_roi, m.n_roi
    for protein in MARKERS:
        frame[protein + "_Tumour_expression"] = t[protein]
        frame[protein + "_TME_expression"] = m[protein]
    for name in ["cyto", "barrier"] + CYTO + ["PanCk", "CD45"]:
        col = name if name in {"cyto", "barrier"} else "z_" + name
        frame[name + "_Tumour"] = t[col]
        frame[name + "_TME"] = m[col]
        frame[name + "_mean"] = (t[col] + m[col]) / 2
        frame[name + "_contrast"] = t[col] - m[col]
    frame["composition_consistent"] = ((frame.PanCk_Tumour_expression > frame.PanCk_TME_expression) &
                                        (frame.CD45_Tumour_expression < frame.CD45_TME_expression))
    for name in ["cyto_mean", "cyto_contrast", "PanCk_contrast", "CD45_contrast"]:
        frame["std_" + name] = (frame[name] - frame[name].mean()) / frame[name].std(ddof=1)
    return frame.reset_index(), long, params


def auc_stats(frame, columns, scope, seed, comparisons=False):
    rows, delta_rows = [], []
    for ei, endpoint in enumerate(["ORR", "DCR"]):
        y = frame[endpoint].to_numpy(int)
        pos, neg = np.flatnonzero(y), np.flatnonzero(1-y)
        rng = np.random.default_rng(seed+ei*100)
        ip = rng.integers(len(pos), size=(BOOT, len(pos)))
        im = rng.integers(len(neg), size=(BOOT, len(neg)))
        labels = np.stack([rng.permutation(y) for _ in range(PERM)])
        observed, boot, kernels = {}, {}, {}
        for col in columns:
            s = frame[col].to_numpy(float)
            kernel = (s[pos, None] > s[neg]).astype(float) + .5*(s[pos, None] == s[neg])
            a = kernel.mean()
            b = kernel[ip[:, :, None], im[:, None, :]].mean(axis=(1, 2))
            observed[col], boot[col], kernels[col] = a, b, kernel
            assert np.isclose(a, roc_auc_score(y, s))
            null = (labels @ rankdata(s) - len(pos)*(len(pos)+1)/2) / (len(pos)*len(neg))
            p = (1 + np.sum(abs(null-.5) >= abs(a-.5)-1e-12)) / (PERM+1)
            lo, hi = np.quantile(b, [.025, .975])
            rows.append({"scope": scope, "endpoint": endpoint, "endpoint_priority": "primary" if endpoint == "ORR" else "secondary",
                         "score": col, "n": len(y), "n_positive": len(pos), "n_negative": len(neg),
                         "auc": a, "ci_low": lo, "ci_high": hi, "permutation_p": p,
                         "bootstrap_replicates": BOOT, "permutations": PERM, "seed": seed+ei*100,
                         "direction": "higher score -> endpoint positive; never flipped"})
        if comparisons:
            for first, second in itertools.combinations(columns, 2):
                change = observed[first] - observed[second]
                lo, hi = np.quantile(boot[first]-boot[second], [.025, .975])
                d = kernels[first]-kernels[second]
                variance = np.var(d.mean(axis=1), ddof=1)/len(pos) + np.var(d.mean(axis=0), ddof=1)/len(neg)
                p = 2*norm.sf(abs(change)/np.sqrt(variance)) if variance else float(change == 0)
                delta_rows.append({"scope": scope, "endpoint": endpoint, "first": first, "second": second,
                                   "n": len(y), "delta_auc_first_minus_second": change, "ci_low": lo, "ci_high": hi,
                                   "paired_delong_p": p, "bootstrap_replicates": BOOT})
    return rows, delta_rows


def firth_models(frame, predictors, model, profiles=True):
    values = frame[predictors].to_numpy(float)
    centers, scales = values.mean(axis=0), values.std(axis=0, ddof=1)
    x = np.column_stack([np.ones(len(frame)), (values-centers)/scales])
    rows, traces = [], []
    for endpoint in ["ORR", "DCR"]:
        y = frame[endpoint].to_numpy(int)
        fitted = fit(x, y)
        for j, name in enumerate(predictors, start=1):
            row = {"model": model, "endpoint": endpoint, "term": name, "n": len(frame),
                   "n_positive": int(y.sum()), "n_predictors": len(predictors),
                   "beta_per_sd": fitted["beta"][j], "OR_per_sd": np.exp(fitted["beta"][j]),
                   "predictor_center": centers[j-1], "predictor_sd": scales[j-1],
                   "intercept": fitted["beta"][0], "max_abs_score": fitted["max_abs_free_score"],
                   "loglik_penalized": fitted["loglik_penalized"]}
            if profiles:
                interval = profile(x, y, fitted, j)
                row.update({k: v for k, v in interval.items() if k != "trace"})
                row["OR_ci_low"] = np.exp(row["beta_ci_low"])
                row["OR_ci_high"] = np.exp(row["beta_ci_high"])
                traces.extend(dict(v, model=model, endpoint=endpoint, term=name) for v in interval["trace"])
            rows.append(row)
    return rows, traces


def residual(values, control):
    x = np.column_stack([np.ones(len(control)), control])
    return values - x @ np.linalg.lstsq(x, values, rcond=None)[0]


def context_stats(frame):
    rows, sources = [], []
    control = frame.cyto_mean.to_numpy()
    target = frame.cyto_contrast.to_numpy()
    rng = np.random.default_rng(SEED+3000)
    samples = rng.integers(len(frame), size=(BOOT, len(frame)))
    for term in ["PanCk_contrast", "CD45_contrast", "barrier_TME"]:
        values = frame[term].to_numpy()
        a, b = residual(target, control), residual(values, control)
        r = pearsonr(a, b).statistic
        from scipy.stats import t as student_t
        p = 2 * student_t.sf(abs(r)*np.sqrt((len(frame)-3)/(1-r*r)), df=len(frame)-3)
        ranked = pearsonr(residual(rankdata(target), rankdata(control)), residual(rankdata(values), rankdata(control))).statistic
        boot = [pearsonr(residual(target[idx], control[idx]), residual(values[idx], control[idx])).statistic for idx in samples]
        lo, hi = np.quantile(boot, [.025, .975])
        rows.append({"context": term, "target": "cyto_contrast", "control": "cyto_mean", "n": len(frame),
                     "partial_pearson_r": r, "ci_low": lo, "ci_high": hi, "two_sided_p": p,
                     "partial_rank_correlation": ranked, "bootstrap_replicates": BOOT,
                     "interpretation": "exploratory association; not causal or calibrated purity"})
        sources.extend({"patient": pid, "context": term, "cyto_contrast_residual": va, "context_residual": vb}
                       for pid, va, vb in zip(frame.patient, a, b))
    result = pd.DataFrame(rows)
    result["bh_q_context3"] = multipletests(result.two_sided_p, method="fdr_bh")[1]
    return result, sources


def main():
    before = protect()
    csv([{"path": p, "sha256_before": h} for p, h in before.items()], "protected_manifest.csv")
    csv(self_checks(), "firth_self_checks.csv")
    roi, ids = raw_data()
    median, mean = aggregate(roi, "median"), aggregate(roi, "mean")
    frame, long, params = build_scores(median, ids)
    alternate, alternate_long, alternate_params = build_scores(mean, ids)
    old = pd.read_csv(V4 / "patient_compartment_expression.csv").set_index(["patient", "compartment"])
    indexed = median.set_index(["patient", "compartment"])
    error = abs(indexed[MARKERS] - old.loc[indexed.index, MARKERS]).to_numpy().max()
    assert error < 1e-9 and frame.ORR.sum() == 9 and frame.DCR.sum() == 14
    csv([{ "check": "V4 median patient expression", "max_absolute_error": error, "passed": True}], "v4_reconciliation.csv")
    csv(frame, "patient_source.csv")
    csv(long, "patient_compartment_source.csv")
    csv(alternate, "patient_source_roi_mean.csv")
    csv(params, "pooled_standardization.csv")
    csv(alternate_params, "pooled_standardization_roi_mean.csv")
    auc_rows, delta_rows = auc_stats(frame, SCORES, "primary_median", SEED, comparisons=True)
    primary, traces = firth_models(frame, ["cyto_mean", "cyto_contrast"], "primary_mean_plus_contrast")
    csv(primary, "results_firth_primary_early.csv")
    print("EARLY PRIMARY AUC", pd.DataFrame(auc_rows)[["endpoint", "score", "auc", "ci_low", "ci_high", "permutation_p"]].to_string(index=False), flush=True)
    print("EARLY FIRTH", pd.DataFrame(primary)[["endpoint", "term", "OR_per_sd", "OR_ci_low", "OR_ci_high", "profile_p"]].to_string(index=False), flush=True)
    all_firth = list(primary)
    for sub, scope, seed in [(alternate, "sensitivity_roi_mean", SEED+500),
                             (frame.loc[frame.composition_consistent], "sensitivity_composition_consistent", SEED+1000)]:
        rows, _ = auc_stats(sub, SCORES, scope, seed)
        auc_rows.extend(rows)
        f, tr = firth_models(sub, ["cyto_mean", "cyto_contrast"], scope)
        all_firth.extend(f); traces.extend(tr)
    for i, protein in enumerate(CYTO):
        rows, _ = auc_stats(frame, [protein+suffix for suffix in ["_Tumour", "_TME", "_mean", "_contrast"]], "single_"+protein, SEED+1500+200*i)
        auc_rows.extend(rows)
        f, tr = firth_models(frame, [protein+"_mean", protein+"_contrast"], "single_"+protein)
        all_firth.extend(f); traces.extend(tr)
    limited, tr = firth_models(frame, ["cyto_mean", "cyto_contrast", "CD45_contrast"], "limited_plus_CD45_contrast")
    all_firth.extend(limited); traces.extend(tr)
    a = pd.DataFrame(auc_rows)
    a["bh_q_within_scope_endpoint"] = a.groupby(["scope", "endpoint"])["permutation_p"].transform(lambda p: multipletests(p, method="fdr_bh")[1])
    a["bh_q_within_scope_both_endpoints"] = a.groupby("scope")["permutation_p"].transform(lambda p: multipletests(p, method="fdr_bh")[1])
    d = pd.DataFrame(delta_rows)
    d["bh_q_within_endpoint6"] = d.groupby("endpoint")["paired_delong_p"].transform(lambda p: multipletests(p, method="fdr_bh")[1])
    d["bh_q_both_endpoints12"] = multipletests(d.paired_delong_p, method="fdr_bh")[1]
    f = pd.DataFrame(all_firth)
    f["bh_q_within_model_endpoint"] = f.groupby(["model", "endpoint"])["profile_p"].transform(lambda p: multipletests(p, method="fdr_bh")[1])
    f["bh_q_within_model_both_endpoints"] = f.groupby("model")["profile_p"].transform(lambda p: multipletests(p, method="fdr_bh")[1])
    csv(a, "results_auc.csv"); csv(d, "results_paired_auc.csv"); csv(f, "results_firth.csv")
    csv(traces, "firth_profile_trace.csv")
    print("Main and sensitivity models done; computing case-deletion and context checks", flush=True)
    loo_auc, loo_firth = [], []
    for pid in ids:
        kept = [x for x in ids if x != pid]
        deleted, _, _ = build_scores(median, kept)
        for mode, sub in [("restandardized64", deleted), ("frozen66", frame.loc[frame.patient.ne(pid)])]:
            for endpoint in ["ORR", "DCR"]:
                for score in SCORES:
                    loo_auc.append({"omitted_patient": pid, "mode": mode, "endpoint": endpoint, "score": score,
                                    "n": len(sub), "auc": roc_auc_score(sub[endpoint], sub[score])})
        fr, _ = firth_models(deleted, ["cyto_mean", "cyto_contrast"], "LOPO_restandardized64", profiles=False)
        loo_firth.extend(dict(r, omitted_patient=pid) for r in fr)
    la, lf = pd.DataFrame(loo_auc), pd.DataFrame(loo_firth)
    csv(la, "results_lopo_auc.csv"); csv(lf, "results_lopo_firth.csv")
    ranges = la.groupby(["mode", "endpoint", "score"], as_index=False).agg(auc_min=("auc", "min"), auc_max=("auc", "max"), n_deletions=("auc", "size"))
    csv(ranges, "results_lopo_auc_ranges.csv")
    franges = lf.groupby(["endpoint", "term"], as_index=False).agg(beta_min=("beta_per_sd", "min"), beta_max=("beta_per_sd", "max"),
                                                                               OR_min=("OR_per_sd", "min"), OR_max=("OR_per_sd", "max"),
                                                                               max_abs_score=("max_abs_score", "max"))
    csv(franges, "results_lopo_firth_ranges.csv")
    context, source = context_stats(frame)
    csv(context, "results_context_partial_correlation.csv"); csv(source, "context_plot_source.csv")
    comp = []
    for marker in ["PanCk", "CD45"]:
        diff = frame[marker+"_Tumour_expression"] - frame[marker+"_TME_expression"]
        comp.append({"marker": marker, "n": len(diff), "median_Tumour_minus_TME": diff.median(),
                     "n_Tumour_higher": int((diff>0).sum()), "n_TME_higher": int((diff<0).sum()),
                     "paired_wilcoxon_p": wilcoxon(diff, alternative="two-sided").pvalue})
    csv(comp, "results_compartment_composition.csv")
    prior_auc = pd.read_csv(V4 / "stats_auc.csv")
    prior_delta = pd.read_csv(V4 / "stats_delta_auc.csv")
    csv(prior_auc.loc[prior_auc.scope.eq("paired33") & prior_auc.predictor.isin(["Tumour_AP3", "Tumour_AP2", "Tumour_PD_L1", "Tumour_cytotoxic", "spatial_AP3"])], "v4_context_auc_unchanged.csv")
    csv(prior_delta.loc[prior_delta.scope.eq("paired33") & prior_delta.base.eq("Tumour_AP3") & prior_delta.extended.eq("spatial_AP3")], "v4_no_increment_unchanged.csv")
    after = protect()
    assert before == after
    csv([{"path": p, "sha256_before": h, "sha256_after": after[p], "unchanged": h == after[p]} for p, h in before.items()], "protected_manifest.csv")
    summary = {"status": "analysis_complete_QA_pending", "n_patients": len(ids), "n_patient_compartment_records": len(long),
               "n_roi_paired_patients": len(roi), "ORR_positive": int(frame.ORR.sum()), "DCR_positive": int(frame.DCR.sum()),
               "analysis_nature": "retrospective exploratory extension informed by already-observed V4 results; not prespecified confirmatory",
               "endpoint_priority": {"ORR": "primary", "DCR": "secondary; always reported"},
               "direction": "T-M fixed; higher tested against endpoint=1; no outcome-selected sign",
               "primary_auc": a.loc[a.scope.eq("primary_median")].to_dict("records"),
               "primary_firth": f.loc[f.model.eq("primary_mean_plus_contrast")].to_dict("records"),
               "paired_auc_comparisons": d.to_dict("records"),
               "context": context.to_dict("records"), "lopo_auc_ranges": ranges.to_dict("records"),
               "lopo_firth_ranges": franges.to_dict("records"),
               "composition_consistent_n": int(frame.composition_consistent.sum()),
               "composition_inconsistent_ids": frame.loc[~frame.composition_consistent, "patient"].tolist(),
               "patient_bootstraps": BOOT, "label_permutations": PERM,
               "firth": "custom Jeffreys likelihood; profile 95% CIs; analytic and independent R checks",
               "mean_contrast_pearson_r": float(frame[["cyto_mean", "cyto_contrast"]].corr().iloc[0, 1]),
               "protected_files_unchanged": len(before), "V4_preserved": True,
               "source_normalization": "reuse V4 verified deposited processed scale; no additional log; outcome-blind upstream processing unverified"}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Analysis complete", flush=True)
    print(context.to_string(index=False), flush=True)
    print(franges.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
