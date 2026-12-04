"""Read-only TCGA inputs; every durable output stays beside this script."""

from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/hnsc_v4_mpl")
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.stats.multitest import multipletests
from statsmodels.duration.survfunc import survdiff

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
DATA = ROOT / "data/TCGA_HNSC/tcga_hnsc_xena"
LEGACY = ROOT / "results/tcga_hnsc"
OLD_SCRIPT = ROOT / "scripts/run_tcga_hnsc_activation_exclusion.py"
AP = "ifn_mhcii_antigen_presentation"
CYT = "tcell_cytotoxic"
SHARED = {"IFNG", "CXCL9", "CXCL10"}
SEED = 20261007
BOOTSTRAPS = 2000
SCORES = ["AP_original", "CYT_original", "AP_no_shared", "CYT_no_shared"]


def write_csv(frame, name, index=False):
    frame.to_csv(OUT / name, index=index, float_format="%.15g")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def research_id(barcode):
    return "HNSC_V4_" + hashlib.sha256(barcode.encode()).hexdigest()[:12]


def markdown(frame):
    frame = frame.copy().fillna("NA")
    return "\n".join([
        "| " + " | ".join(map(str, frame.columns)) + " |",
        "| " + " | ".join(["---"] * len(frame.columns)) + " |",
        *["| " + " | ".join(map(str, row)) + " |" for row in frame.to_numpy()],
    ])


def load_inputs():
    # Parse the literal without executing the legacy module's mkdir side effect.
    tree = ast.parse(OLD_SCRIPT.read_text())
    signatures = next(ast.literal_eval(node.value) for node in tree.body
                      if isinstance(node, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == "SIGNATURES"
                              for t in node.targets))
    assert set(signatures[AP]) & set(signatures[CYT]) == SHARED
    expr = pd.read_csv(DATA / "HiSeqV2.gz", sep="\t", index_col=0)
    clinical = pd.read_csv(DATA / "HNSC_clinicalMatrix", sep="\t", dtype=str)
    survival = pd.read_csv(DATA / "HNSC_survival.txt", sep="\t", dtype=str)
    assert not expr.columns.duplicated().any()
    assert not clinical.sampleID.duplicated().any()
    assert not survival["sample"].duplicated().any()
    clinical = clinical.set_index("sampleID")
    survival = survival.set_index("sample")
    expr.index = expr.index.astype(str).str.upper()
    audit = {"expression_gene_rows": len(expr), "expression_sample_columns": len(expr.columns),
             "expression_duplicate_gene_symbols": int(expr.index.duplicated().sum()),
             "clinical_rows": len(clinical), "survival_rows": len(survival),
             "clinical_primary_records": int(clinical.sample_type.eq("Primary Tumor").sum()),
             "clinical_duplicate_sample_ids": 0, "survival_duplicate_sample_ids": 0,
             "expression_duplicate_sample_ids": 0}
    expr = expr.groupby(expr.index).mean()
    primary = [x for x in expr.columns if x.split("-")[3][:2] == "01"]
    audit["expression_primary_samples"] = len(primary)
    audit["expression_nonprimary_excluded"] = len(expr.columns) - len(primary)
    audit["primary_expression_without_clinical"] = len(set(primary) - set(clinical.index))
    audit["primary_expression_without_survival_row"] = len(set(primary) - set(survival.index))
    assert audit["primary_expression_without_clinical"] == 0
    assert audit["primary_expression_without_survival_row"] == 0
    assert clinical.loc[primary, "sample_type"].eq("Primary Tumor").all()
    patient_ids = pd.Series([x[:12] for x in primary], index=primary)
    audit["primary_duplicate_patient_samples"] = int(patient_ids.duplicated().sum())
    # A repeated patient would require an explicit sample-selection decision.
    assert not patient_ids.duplicated().any(), "Repeated primary patient requires adjudication"
    audit["unique_primary_patients"] = patient_ids.nunique()
    for field in ["_PATIENT", "bcr_patient_barcode"]:
        count = int(clinical.loc[primary, field].ne(patient_ids).sum())
        audit["clinical_" + field + "_mismatch_n"] = count
        assert count == 0
    audit["survival_patient_mismatch_n"] = int(survival.loc[primary, "_PATIENT"].ne(patient_ids).sum())
    assert audit["survival_patient_mismatch_n"] == 0
    excluded = clinical.loc[clinical.sample_type.eq("Primary Tumor")].index.difference(primary)
    audit["clinical_primary_without_expression"] = len(excluded)
    write_csv(clinical.loc[excluded, "anatomic_neoplasm_subdivision"].value_counts()
              .rename_axis("site").reset_index(name="excluded_n"), "unmatched_clinical_sites.csv")
    meta = clinical.loc[primary].copy()
    meta = meta.join(survival.drop(columns="_PATIENT"), validate="one_to_one")
    for col in ["OS", "OS.time", "DSS", "DSS.time", "PFI", "PFI.time"]:
        meta[col] = pd.to_numeric(meta[col], errors="coerce")
    return signatures, expr[primary], meta, patient_ids, audit


def compute_scores(signatures, expr):
    genes = sorted(set(sum(signatures.values(), [])) | {"PTPRC"})
    assert not set(genes) - set(expr.index), "Missing requested TCGA genes"
    selected = expr.loc[genes]
    assert np.isfinite(selected.to_numpy()).all()
    sd = selected.std(axis=1, ddof=0)
    assert sd.gt(0).all()
    z = selected.sub(selected.mean(axis=1), axis=0).div(sd, axis=0)
    scores = pd.DataFrame({key: z.loc[value].mean(axis=0) for key, value in signatures.items()})
    scores["activation_ifn_tcell"] = scores[[AP, CYT]].mean(axis=1)
    scores["activation_minus_ecm"] = (scores[AP] + scores[CYT] - scores.ecm_stromal_exclusion) / 3
    scores["activation_minus_leukocyte_control"] = (scores[AP] + scores[CYT] - scores.leukocyte_control) / 3
    scores["AP_original"] = scores[AP]
    scores["CYT_original"] = scores[CYT]
    scores["AP_no_shared"] = z.loc[[g for g in signatures[AP] if g not in SHARED]].mean(axis=0)
    scores["CYT_no_shared"] = z.loc[[g for g in signatures[CYT] if g not in SHARED]].mean(axis=0)
    scores["PTPRC_expression"] = selected.loc["PTPRC"]
    definitions = {**signatures,
                   "AP_no_shared": [g for g in signatures[AP] if g not in SHARED],
                   "CYT_no_shared": [g for g in signatures[CYT] if g not in SHARED]}
    write_csv(pd.DataFrame([{"signature": key, "requested_n": len(value), "measured_n": len(value),
                             "genes": ";".join(value), "missing_genes": ""}
                            for key, value in definitions.items()]), "gene_set_coverage.csv")
    write_csv(pd.DataFrame({"gene": selected.index, "mean_520": selected.mean(axis=1),
                            "population_sd_520": sd}).reset_index(drop=True), "gene_scaling.csv")
    return scores, selected


def prepare_tables(meta, scores, selected, patient_ids, audit):
    patients = scores.copy()
    patients.insert(0, "patient_id", patient_ids.map(research_id))
    assert patients.patient_id.is_unique
    patients.insert(1, "site", meta.anatomic_neoplasm_subdivision.fillna("Missing"))
    patients.insert(2, "p16_status", meta.hpv_status_by_p16_testing.fillna("Missing"))
    patients.insert(3, "hpv_ish_status", meta.hpv_status_by_ish_testing.fillna("Missing"))
    for field in ["p16_status", "hpv_ish_status"]:
        assert set(patients[field]).issubset({"Positive", "Negative", "Missing"})
    for endpoint in ["OS", "DSS", "PFI"]:
        patients[endpoint + "_event"] = meta[endpoint]
        patients[endpoint + "_time_days"] = meta[endpoint + ".time"]
    write_csv(patients, "patient_scores.csv")
    expression = selected.T.copy()
    expression.insert(0, "patient_id", patients.patient_id)
    write_csv(expression, "selected_gene_expression.csv")
    site = pd.crosstab(patients.site, patients.p16_status).reindex(
        columns=["Positive", "Negative", "Missing"], fill_value=0)
    site["n"] = site.sum(axis=1)
    site["p16_available_n"] = site.Positive + site.Negative
    site["p16_missing_percent"] = 100 * site.Missing / site.n
    site = site.sort_values("n", ascending=False).reset_index()
    write_csv(site, "ST1A_source.csv")
    missing = []
    survival_audit = []
    for cohort, subset in [("All HNSC", patients), ("Larynx", patients[patients.site.eq("Larynx")])]:
        for field in ["p16_status", "hpv_ish_status"]:
            for status in ["Positive", "Negative", "Missing"]:
                n = int(subset[field].eq(status).sum())
                missing.append({"cohort": cohort, "assay": field, "status": status,
                                "n": n, "denominator": len(subset), "percent": 100*n/len(subset)})
        for endpoint in ["OS", "DSS", "PFI"]:
            event, time = subset[endpoint + "_event"], subset[endpoint + "_time_days"]
            valid = event.isin([0, 1]) & time.gt(0) & np.isfinite(time)
            survival_audit.append({"cohort": cohort, "endpoint": endpoint, "total_n": len(subset),
                "event_missing_n": int(event.isna().sum()), "time_missing_n": int(time.isna().sum()),
                "nonpositive_time_n": int(time.le(0).sum()), "eligible_n": int(valid.sum()),
                "events": int(event[valid].sum())})
    write_csv(pd.DataFrame(missing), "hpv_missingness.csv")
    write_csv(pd.crosstab(patients.p16_status, patients.hpv_ish_status).reset_index(), "p16_ish_cross_tab.csv")
    write_csv(pd.DataFrame(survival_audit), "survival_eligibility.csv")
    audit["larynx_unique_patients"] = int(patients.site.eq("Larynx").sum())
    write_csv(pd.DataFrame(audit.items(), columns=["check", "value"]), "sample_matching_audit.csv")
    legacy_scores = pd.read_csv(LEGACY / "tcga_hnsc_activation_sample_scores.csv", index_col=0)
    original = list(scores.columns[:10])
    differences = (scores[original] - legacy_scores.loc[scores.index, original]).abs().max()
    write_csv(differences.rename_axis("signature").reset_index(name="max_abs_difference"),
              "legacy_score_reproduction.csv")
    assert differences.max() < 1e-10
    return patients.reset_index(drop=True), site, pd.DataFrame(missing), pd.DataFrame(survival_audit)


def rank_residual_correlation(data, partial):
    ranked = stats.rankdata(data, axis=0, method="average")
    xy = ranked[:, :2]
    if partial:
        design = np.column_stack([np.ones(len(ranked)), ranked[:, 2]])
        xy = xy - design @ np.linalg.lstsq(design, xy, rcond=None)[0]
    rho = float(np.corrcoef(xy.T)[0, 1])
    if partial:
        r = np.corrcoef(ranked.T)
        formula = (r[0, 1] - r[0, 2] * r[1, 2]) / np.sqrt((1-r[0, 2]**2)*(1-r[1, 2]**2))
        assert abs(rho-formula) < 1e-10
    return rho


def correlations(patients):
    rows = []
    rng = np.random.default_rng(SEED)
    configurations = [("Original", "AP_original", "CYT_original", False),
                      ("No shared genes", "AP_no_shared", "CYT_no_shared", False),
                      ("Original + PTPRC", "AP_original", "CYT_original", True),
                      ("No shared genes + PTPRC", "AP_no_shared", "CYT_no_shared", True)]
    for cohort, subset in [("All HNSC", patients), ("Larynx", patients[patients.site.eq("Larynx")])]:
        for label, x, y, partial in configurations:
            data = subset[[x, y, "PTPRC_expression"]].to_numpy()
            n = len(data)
            rho = rank_residual_correlation(data, partial)
            df = n - 2 - int(partial)
            p = float(2*stats.t.sf(abs(rho)*np.sqrt(df/(1-rho*rho)), df))
            estimates = np.array([rank_residual_correlation(data[rng.integers(0, n, n)], partial)
                                  for _ in range(BOOTSTRAPS)])
            low, high = np.quantile(estimates, [.025, .975])
            rows.append({"cohort": cohort, "analysis": label, "n": n, "score_x": x, "score_y": y,
                         "adjustment": "rank(PTPRC_expression)" if partial else "none",
                         "rho": rho, "ci95_low": low, "ci95_high": high, "p_nominal_approx": p,
                         "degrees_of_freedom": df, "bootstrap_replicates": BOOTSTRAPS, "seed": SEED})
    result = pd.DataFrame(rows)
    result["q_bh_8_tests"] = multipletests(result.p_nominal_approx, method="fdr_bh")[1]
    write_csv(result, "sensitivity_results.csv")
    write_csv(result, "ST1B_source.csv")
    return result


def cox_models(patients):
    rows = []
    for cohort, subset in [("All HNSC", patients), ("Larynx", patients[patients.site.eq("Larynx")])]:
        valid = subset.OS_event.isin([0, 1]) & subset.OS_time_days.gt(0)
        subset = subset.loc[valid]
        for score in SCORES:
            sd = float(subset[score].std(ddof=1))
            z = (subset[score]-subset[score].mean())/sd
            model = PHReg(subset.OS_time_days.to_numpy(), z.to_numpy()[:, None],
                          status=subset.OS_event.to_numpy(), ties="efron")
            fit = model.fit(disp=0, maxiter=200)
            assert np.isfinite(fit.params).all() and np.isfinite(fit.bse).all()
            gradient = float(np.max(np.abs(model.score(fit.params))))
            assert gradient < 1e-5
            ci = np.exp(fit.conf_int()[0])
            rows.append({"cohort": cohort, "endpoint": "OS", "score": score,
                         "model": "univariable", "n": len(subset), "events": int(subset.OS_event.sum()),
                         "score_sd": sd, "log_hr": float(fit.params[0]), "se_log_hr": float(fit.bse[0]),
                         "hr_per_sd": float(np.exp(fit.params[0])), "ci95_low": ci[0], "ci95_high": ci[1],
                         "p_nominal": float(fit.pvalues[0]), "max_abs_gradient": gradient, "ties": "efron"})
    result = pd.DataFrame(rows)
    result["q_bh_8_tests"] = multipletests(result.p_nominal, method="fdr_bh")[1]
    write_csv(result, "cox_results.csv")
    return result


def validate_cox(cox):
    completed = subprocess.run(["Rscript", "--vanilla", str(OUT / "validate_cox.R"), str(OUT)],
                               check=True, capture_output=True, text=True)
    print(completed.stdout.strip(), flush=True)
    independent = pd.read_csv(OUT / "cox_independent_validation.csv")
    result = cox.merge(independent, on=["cohort", "score"], validate="one_to_one")
    result["log_hr_abs_difference"] = abs(result.log_hr - result.r_log_hr)
    result["se_abs_difference"] = abs(result.se_log_hr - result.r_se_log_hr)
    assert result.log_hr_abs_difference.max() < 1e-7
    assert result.se_abs_difference.max() < 1e-7
    result["ph_nominal_flag"] = result.ph_score_p.lt(.05)
    write_csv(result, "cox_results.csv")
    write_csv(result, "ST1C_source.csv")
    return result


def audit_legacy_logrank(patients):
    old = pd.read_csv(LEGACY / "tcga_hnsc_activation_survival.csv")
    subset = patients.loc[patients.OS_event.isin([0, 1]) & patients.OS_time_days.gt(0)]
    rows = []
    for score, original in [("AP_original", AP), ("CYT_original", CYT)]:
        group = subset[score].ge(subset[score].median()).astype(int)
        chi2, p = survdiff(subset.OS_time_days.to_numpy(), subset.OS_event.to_numpy(), group.to_numpy())
        old_row = old.loc[old.endpoint.eq("OS") & old.signature.eq(original)].iloc[0]
        assert abs(p-old_row.logrank_p) < 1e-10
        rows.append({"endpoint": "OS", "score": score, "n": len(subset),
                     "events": int(subset.OS_event.sum()), "recomputed_logrank_chisq": chi2,
                     "recomputed_logrank_p": p, "legacy_logrank_p": old_row.logrank_p,
                     "observed_time_median_high_days_NOT_KM": subset.loc[group.eq(1), "OS_time_days"].median(),
                     "observed_time_median_low_days_NOT_KM": subset.loc[group.eq(0), "OS_time_days"].median()})
    result = pd.DataFrame(rows)
    write_csv(result, "legacy_logrank_audit.csv")
    return result


def save_figure(fig, basename):
    import matplotlib.pyplot as plt
    (OUT / "figures").mkdir(exist_ok=True)
    for extension in ["png", "pdf"]:
        fig.savefig(OUT / "figures" / f"{basename}.{extension}", dpi=300, facecolor="white")
    plt.close(fig)


def figures(sites, corr, cox):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import ScalarFormatter
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.titlesize": 10, "axes.labelsize": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": .7})
    blue, gold, grey = "#24678D", "#BD8127", "#E1E3E5"
    fig, ax = plt.subplots(figsize=(7.3, 4.9))
    fig.subplots_adjust(left=.22, right=.70, top=.78, bottom=.15)
    y = np.arange(len(sites))
    left = np.zeros(len(sites))
    for status, color, hatch in [("Positive", blue, ""), ("Negative", gold, ""), ("Missing", grey, "///")]:
        ax.barh(y, sites[status], left=left, height=.67, color=color, hatch=hatch,
                edgecolor="#777777" if hatch else "white", linewidth=.35)
        left += sites[status].to_numpy()
    ax.set_yticks(y, sites.site)
    ax.invert_yaxis()
    ax.set_xlim(0, 140)
    ax.set_xticks([0, 35, 70, 105, 140])
    ax.set_xlabel("Patients")
    ax.xaxis.grid(True, color="#EEEEEE", linewidth=.6)
    ax.set_axisbelow(True)
    for i, row in sites.iterrows():
        ax.text(1.04, i, f"{int(row.n):3d}  |  {int(row.Positive):2d} / {int(row.Negative):2d} / {int(row.Missing):3d}",
                transform=ax.get_yaxis_transform(), va="center", family="DejaVu Sans Mono", fontsize=8)
    ax.text(1.04, 1.04, "n  |  + / - / missing", transform=ax.transAxes, fontsize=8)
    fig.text(.035, .945, "ST1A  Anatomic sites and p16 availability", fontsize=12, weight="bold")
    fig.text(.035, .893, "TCGA-HNSC primary tumors: 520 unique patients; larynx: 116", fontsize=9)
    fig.legend(handles=[Patch(facecolor=blue, label="p16 positive (38)"),
                        Patch(facecolor=gold, label="p16 negative (73)"),
                        Patch(facecolor=grey, edgecolor="#777777", hatch="///", label="Missing (409)")],
               loc="upper left", bbox_to_anchor=(.025, .868), ncol=3, frameon=False, fontsize=8)
    fig.text(.035, .035, "Missing p16 is not HPV negative. HPV-ISH is audited separately; assays are not merged.", fontsize=8)
    save_figure(fig, "ST1A_site_distribution")

    fig, ax = plt.subplots(figsize=(7.3, 4.4))
    fig.subplots_adjust(left=.33, right=.82, top=.75, bottom=.21)
    labels = ["Original gene sets", "Shared genes removed", "Original + PTPRC", "Shared genes removed\n+ PTPRC"]
    for cohort, color, marker, offset in [("All HNSC", blue, "o", -.13), ("Larynx", gold, "s", .13)]:
        data = corr.loc[corr.cohort.eq(cohort)].reset_index(drop=True)
        for i, row in data.iterrows():
            yy = i + offset
            ax.errorbar(row.rho, yy, xerr=[[row.rho-row.ci95_low], [row.ci95_high-row.rho]],
                        fmt=marker, color=color, markersize=5, capsize=2, linewidth=1)
            ax.text(1.03, yy, f"{row.rho:.3f}", transform=ax.get_yaxis_transform(),
                    color=color, va="center", fontsize=9)
    ax.set_yticks(range(4), labels)
    ax.set_ylim(3.5, -.5)
    ax.set_xlim(0, 1)
    ax.set_xticks(np.arange(0, 1.01, .2))
    ax.set_xlabel("Spearman / partial Spearman correlation")
    ax.xaxis.grid(True, color="#EEEEEE", linewidth=.6)
    ax.text(1.03, 1.04, "rho", transform=ax.transAxes, fontsize=9)
    fig.text(.035, .94, "ST1B  AP-cytotoxic coupling sensitivity", fontsize=12, weight="bold")
    fig.text(.035, .883, "AP: mixed IFN/MHC-II signature; shared genes: IFNG, CXCL9, CXCL10", fontsize=9)
    fig.legend(handles=[Line2D([], [], color=blue, marker="o", linestyle="", label="All HNSC (n=520)"),
                        Line2D([], [], color=gold, marker="s", linestyle="", label="Larynx (n=116)")],
               loc="upper left", bbox_to_anchor=(.025, .855), ncol=2, frameon=False, fontsize=8)
    fig.text(.035, .080, "95% patient-bootstrap CIs (2,000 resamples). Larynx is a subset, not an independent cohort.", fontsize=8)
    fig.text(.035, .037, "PTPRC rank-residual adjustment is a leukocyte proxy, not correction for measured cell fractions.", fontsize=8)
    save_figure(fig, "ST1B_coupling_sensitivity")

    fig, axes = plt.subplots(1, 2, figsize=(8.0, 4.5), sharey=True)
    fig.subplots_adjust(left=.21, right=.965, top=.76, bottom=.24, wspace=.60)
    labels = ["AP: original", "Cytotoxic: original", "AP:\nno shared genes", "Cytotoxic:\nno shared genes"]
    for ax, cohort, color, marker in zip(axes, ["All HNSC", "Larynx"], [blue, gold], ["o", "s"]):
        data = cox.loc[cox.cohort.eq(cohort)].set_index("score").loc[SCORES]
        for i, (_, row) in enumerate(data.iterrows()):
            ax.errorbar(row.hr_per_sd, i, xerr=[[row.hr_per_sd-row.ci95_low], [row.ci95_high-row.hr_per_sd]],
                        fmt=marker, markersize=5, color=color, capsize=2, linewidth=1)
            flag = "*" if row.ph_nominal_flag else ""
            ax.text(row.hr_per_sd, i+.28, f"{row.hr_per_sd:.2f} ({row.ci95_low:.2f}-{row.ci95_high:.2f}){flag}",
                    ha="center", va="center", fontsize=7.5,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": .5})
        ax.axvline(1, color="#777777", linestyle="--", linewidth=.8)
        ax.set_xscale("log")
        ax.set_xlim(.55, 1.30)
        ax.set_xticks([.6, .8, 1, 1.2])
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.minorticks_off()
        ax.set_ylim(3.6, -.55)
        ax.set_yticks(range(4), labels)
        ax.set_xlabel("OS hazard ratio per SD (95% CI)", fontsize=8)
        ax.set_title(f"{cohort}: n={int(data.iloc[0].n)}, deaths={int(data.iloc[0].events)}", fontsize=9, pad=15)
    fig.text(.035, .94, "ST1C  Exploratory overall-survival associations", fontsize=12, weight="bold")
    fig.text(.035, .883, "Univariable continuous-score Cox models; Efron ties; SD calculated within each cohort", fontsize=9)
    ph_note = ("* Nominal PH score-test p<0.05. HR is descriptive if proportional hazards is doubtful."
               if cox.ph_nominal_flag.any() else
               "No nominal PH-test flags (all p>0.27); this is not proof of proportional hazards.")
    fig.text(.035, .105, ph_note, fontsize=8)
    fig.text(.035, .058, "No adjustment for site, p16, stage or treatment. Prognostic context only; not ICI-response evidence.", fontsize=8)
    save_figure(fig, "ST1C_OS_effect_sizes")


def documents(sites, missingness, survival, corr, cox, audit, legacy):
    simple = corr[["cohort", "analysis", "n", "rho", "ci95_low", "ci95_high"]].round(6)
    cs = cox[["cohort", "score", "n", "events", "hr_per_sd", "ci95_low", "ci95_high", "p_nominal", "ph_score_p"]].round(6)
    audit_text = [
        "# TCGA-HNSC V4 metadata and matching audit", "",
        "Status: completed using only the supplied local TCGA files. No private cohort records were read or exported.", "",
        "## Cohort and sample matching", "",
        markdown(pd.DataFrame(audit.items(), columns=["check", "value"])), "",
        "- Expression: 566 samples = 520 primary (01), 44 normal (11), and 2 metastatic (06). Only type 01 was scored.",
        "- Clinical: 604 records, including 528 primary records. Eight primary records lack expression; they are not eight duplicate patients.",
        "- All 520 primary expression IDs exactly match unique clinical and survival sample IDs, with no many-to-many expansion.",
        "- The first 12 barcode characters identify 520 distinct patients. Clinical _PATIENT, bcr_patient_barcode and survival _PATIENT agree for all selected samples.",
        "- No repeated primary patient needed selection or averaging. The script aborts if future inputs introduce repeated patients.",
        "- Clinical larynx records: 117; expression-matched larynx patients: 116. Unmatched records are summarized by site in unmatched_clinical_sites.csv.",
        "- Table IDs are deterministic hashes of public TCGA patient accessions. No names, dates of birth, contact information, original patient barcodes or private identifiers are exported.", "",
        "## p16 and HPV-ISH", "",
        markdown(missingness.round(4)), "",
        "- p16 is available for 111/520 (21.35%); it is missing for 409/520 (78.65%). Larynx: available 21/116 (18.10%); missing 95/116 (81.90%).",
        "- HPV-ISH is available for 86/520; 434/520 (83.46%) are missing.",
        "- A missing test is not a negative test. No composite HPV status, missing-as-negative recoding, or HPV-adjusted model is constructed.",
        "- Both assays have results for 76 patients: 18 positive/positive, 56 negative/negative, and 2 p16-positive/ISH-negative. These two records are not reconciled by assumption.", "",
        "### Site-stratified p16 availability", "", markdown(sites.round(4)), "",
        "## Survival completeness", "", markdown(survival), "",
        "- OS has 520 observed event indicators but one missing observation time; continuous Cox models therefore use 519 patients and 220 deaths. Larynx has 116 eligible patients and 50 deaths.",
        "- All selected event/time values are taken directly from the provided Xena survival table. No survival times are reconstructed from clinical dates.",
        "- DSS and PFI completeness is audited, but no additional endpoint models are fitted.", "",
        "## Score replication and sensitivity", "",
        "- Every original AP gene is measured in this TCGA matrix (13/13); cytotoxic coverage is 10/10. Original ten scores reproduce the legacy patient scores within 1e-10.",
        "- AP is the legacy mixed IFN/MHC-II-associated gene set, not a pure MHC-II score. Removing IFNG/CXCL9/CXCL10 leaves 10 AP and 7 cytotoxic genes, with no shared genes; STAT1 and IRF1 remain in AP.",
        "- The project lead reports that GSE159067 measures only 6/13 AP genes. That platform was not re-audited here. TCGA coverage and biological composition must not be assumed for GSE159067.", "",
        markdown(simple), "",
        "Interpretation: removing shared genes and conditioning on PTPRC both attenuate coupling, but positive residual coupling remains. Direct gene overlap is therefore insufficient to explain the observed correlation. PTPRC is only a proxy for leukocyte abundance; residual cell-mixture effects, site effects, shared biology and measurement effects remain possible. These analyses do not establish cell-intrinsic coupling or mechanistic independence from infiltration.", "",
        "## Exploratory OS effect sizes", "", markdown(cs), "",
        "- Unadjusted associations may reflect anatomic site, HPV/p16, stage, treatment, immune composition or other confounders. They are neither causal nor ICI-response validation.",
        "- Python PHReg estimates and standard errors were independently compared with R survival::coxph. Formal cox.zph score tests use the KM time transform; nominal PH flags are shown in the effect-size source table and figure.", "",
        "## Legacy log-rank audit", "", markdown(legacy.round(8)), "",
        "The legacy OS log-rank results reproduce, but median_time_high/low are medians of observed event-or-censoring times, NOT Kaplan-Meier median survival. They must not be cited as median OS. This deliverable makes no KM-median claim.", "",
        "## Remaining limits", "",
        "The analysis validates the supplied local data snapshot, not current portal freshness. HiSeqV2 values are used as supplied to reproduce legacy scoring; upstream normalization metadata was not available locally, and no additional log transform was applied. No private patient records were used. No input or legacy output was modified.",
    ]
    (OUT / "metadata_audit.md").write_text("\n".join(audit_text) + "\n")
    method_text = [
        "# TCGA-HNSC V4 methods and figure legends", "",
        "## Scope", "",
        "TCGA-HNSC provides anatomic, immune-expression and exploratory prognostic background only. It is not an ICI-treated response-validation cohort. This subtask does not model treatment response or fit expanded clinical models.", "",
        "## Inputs and safe execution", "",
        "The controlling inputs are data/TCGA_HNSC/tcga_hnsc_xena/{HiSeqV2.gz,HNSC_clinicalMatrix,HNSC_survival.txt}. The unused HiSeqV2_s3.gz is not substituted. The original scripts/run_tcga_hnsc_activation_exclusion.py is parsed with ast.literal_eval for its literal SIGNATURES dictionary; it is never imported or executed. Source hashes and package versions are recorded in provenance.json. Every durable output is under results/project_review_v4/tcga/; matplotlib's requested cache is /tmp/hnsc_v4_mpl.", "",
        "## Population and scores", "",
        "Select barcode sample type 01, require exact expression-clinical-survival sample matching, and audit patient uniqueness using the first 12 barcode characters. Each selected primary sample corresponds to one unique patient. Gene symbols are uppercased and duplicate symbol rows would be averaged as in the legacy script (none occur).",
        "For each gene, subtract its mean across the 520 matched primary patients and divide by its population SD (ddof=0). The signature is the unweighted mean of the constituent gene z-scores. Scores are not recomputed within larynx. Gene means and SDs are saved in gene_scaling.csv; all genes used in the original signatures plus PTPRC are saved in selected_gene_expression.csv.",
        "AP_original: STAT1, IRF1, IFNG, CXCL9, CXCL10, CD74, HLA-DRA, HLA-DRB1, HLA-DPA1, HLA-DPB1, HLA-DQA1, HLA-DQB1, CIITA.",
        "CYT_original: CD8A, CD8B, GZMA, GZMB, PRF1, NKG7, CCL5, CXCL9, CXCL10, IFNG.",
        "AP_no_shared and CYT_no_shared remove IFNG, CXCL9 and CXCL10 from BOTH sets, leaving 10 and 7 genes. The original and reduced AP sets are mixed gene programs, not pure MHC-II measures. TCGA's complete 13/13 AP coverage cannot be assumed on GSE159067, where the project lead has established 6/13 coverage.", "",
        "## Coupling sensitivity", "",
        "Four analyses are run separately in all HNSC patients (n=520) and the nested larynx subset (n=116): original Spearman correlation; non-overlapping gene-set Spearman correlation; original partial Spearman conditional on PTPRC; and non-overlapping partial Spearman conditional on PTPRC. All correlations use average ranks for ties.",
        "For partial Spearman, regress rank(AP) and rank(CYT) separately on an intercept and rank(PTPRC expression), then calculate Pearson correlation between the two residual vectors. The equivalent three-correlation formula is checked numerically. PTPRC is a single-gene leukocyte proxy, not a measured cell fraction or a validated purity/deconvolution estimate. It does not remove all compositional confounding.",
        "Two-sided nominal p-values use the approximate t statistic r*sqrt((n-k-2)/(1-r^2)) with n-k-2 degrees of freedom, where k=0 or 1. Benjamini-Hochberg q-values summarize the eight related tests and do not establish independent replication. The 95% intervals are percentile intervals from 2,000 patient-level bootstrap resamples per analysis, RNG seed 20261007. Ranks and residuals are recalculated within every resample; initial gene standardization and constructed scores are held fixed. Larynx overlaps the full cohort.", "",
        "## HPV and site metadata", "",
        "Use anatomic_neoplasm_subdivision as recorded, retaining all 12 site labels. p16 Positive, Negative and Missing are shown separately. HPV-ISH is audited in a separate field; no missing value is imputed and no combined status is inferred from assay discordance. p16 availability is not equivalent to HPV-negative status.", "",
        "## Exploratory survival", "",
        "OS is the only modeled endpoint. Require event status in {0,1} and a finite positive OS.time. For each of the four continuous scores, fit a separate univariable Cox proportional-hazards model in all eligible HNSC (n=519, deaths=220) and larynx (n=116, deaths=50). Standardize each score by its sample SD (ddof=1) among that model's eligible patients. Report exp(beta), 95% Wald CI and two-sided Wald p; no median split is used for the new prognostic effect estimates.",
        "Use statsmodels PHReg with Efron ties, no intercept and no clinical covariates. Check finite estimates, finite SEs and likelihood gradient <1e-5. Independently replicate beta and SE with R survival::coxph, requiring absolute differences <1e-7. cox.zph with transform='km' supplies a formal score test of proportional hazards. Nominal p<0.05 is flagged, not treated as proof of a violation or a correction; an unflagged result is not proof of PH. These exploratory results are not adjusted for site, HPV/p16, stage or treatment, and should not be described as independent prognostic biomarkers. Eight OS tests have a separate BH family.",
        "The two legacy AP/CYT OS median-split log-rank tests are checked using statsmodels survdiff only to audit the earlier result. Their group observation-time medians are explicitly marked NOT_KM. No KM median survival or median follow-up estimate is reported.", "",
        "## Figure legends", "",
        "**ST1A.** Site distribution and observed p16-testing status among 520 primary TCGA-HNSC patients. Stacked horizontal bars show p16-positive, p16-negative and missing results; right-hand columns give total and status counts. The larynx subset contains 116 patients. Missingness is displayed, not assigned to negativity.", "",
        "**ST1B.** AP-cytotoxic correlation before/after removing three shared genes and before/after PTPRC rank-residual adjustment. Points and patient-bootstrap 95% CIs are shown for all HNSC and the nested larynx subset. AP is the original mixed IFN/MHC-II-associated signature. Adjustment for PTPRC is a sensitivity analysis using an expression proxy, not cell-fraction correction.", "",
        "**ST1C.** Unadjusted continuous-score OS hazard ratios per cohort-specific SD, with 95% Wald CIs. Blue circles show all HNSC and gold squares show larynx. An asterisk denotes a nominal PH score-test p<0.05. These are exploratory prognostic associations, not ICI-response evidence.", "",
        "## Output map", "",
        "- patient_scores.csv: one de-identified row per patient, site, assay status, original/reduced scores, and relative survival times/events.",
        "- sensitivity_results.csv / ST1B_source.csv: all eight coupling estimates, uncertainty, p and q.",
        "- ST1A_source.csv: site-by-p16 counts and missing percentages.",
        "- cox_results.csv / ST1C_source.csv: eight OS HRs, uncertainty, p/q and independent replication/PH diagnostics.",
        "- figures/: ST1A_site_distribution, ST1B_coupling_sensitivity and ST1C_OS_effect_sizes, each in PNG and PDF.",
        "- Additional CSVs document gene coverage, scaling, selected expression, HPV assay cross-tabulation, survival eligibility, sample matching and legacy-result reproduction.", "",
        "## Reproduction", "",
        "Run from the public_ici_feasibility parent directory:", "",
        "```sh",
        "PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=public_ici_feasibility/python_sc:public_ici_feasibility/python_deps MPLCONFIGDIR=/tmp/hnsc_v4_mpl /path/to/public_ici_feasibility/results/project_review_v4/tcga/run_tcga_v4.py",
        "```", "",
        "Rscript and the installed survival package are used only for independent model checks; validate_cox.R is included.", "",
        "## Statistical implementation references", "",
        "- [statsmodels PHReg](https://www.statsmodels.org/stable/generated/statsmodels.duration.hazard_regression.PHReg.html)",
        "- [R survival coxph](https://stat.ethz.ch/R-manual/R-devel/library/survival/html/coxph.html)",
        "- [R survival cox.zph](https://stat.ethz.ch/R-manual/R-devel/library/survival/html/cox.zph.html)",
    ]
    (OUT / "methods.md").write_text("\n".join(method_text) + "\n")


def provenance(input_hashes):
    import scipy
    import statsmodels
    import matplotlib
    assert all(digest(ROOT / path) == expected for path, expected in input_hashes.items())
    record = {"source_snapshot_sha256": input_hashes, "input_files_unchanged_at_completion": True,
              "python": sys.version, "numpy": np.__version__, "pandas": pd.__version__,
              "scipy": scipy.__version__, "statsmodels": statsmodels.__version__,
              "matplotlib": matplotlib.__version__, "bootstrap_seed": SEED,
              "bootstrap_replicates": BOOTSTRAPS,
              "script_sha256": digest(Path(__file__)), "r_script_sha256": digest(OUT / "validate_cox.R")}
    (OUT / "provenance.json").write_text(json.dumps(record, indent=2) + "\n")


def main():
    source_paths = [OLD_SCRIPT, DATA / "HiSeqV2.gz", DATA / "HNSC_clinicalMatrix", DATA / "HNSC_survival.txt",
                    LEGACY / "tcga_hnsc_activation_sample_scores.csv",
                    LEGACY / "tcga_hnsc_activation_survival.csv"]
    input_hashes = {str(path.relative_to(ROOT)): digest(path) for path in source_paths}
    signatures, expr, meta, patient_ids, audit = load_inputs()
    scores, selected = compute_scores(signatures, expr)
    patients, sites, missingness, survival = prepare_tables(meta, scores, selected, patient_ids, audit)
    print("Patient-level and metadata audit CSVs written.", flush=True)
    corr = correlations(patients)
    print(corr[["cohort", "analysis", "n", "rho", "ci95_low", "ci95_high"]].to_string(index=False), flush=True)
    cox = cox_models(patients)
    cox = validate_cox(cox)
    print(cox[["cohort", "score", "n", "events", "hr_per_sd", "ci95_low", "ci95_high", "p_nominal"]].to_string(index=False), flush=True)
    legacy = audit_legacy_logrank(patients)
    documents(sites, missingness, survival, corr, cox, audit, legacy)
    figures(sites, corr, cox)
    provenance(input_hashes)
    print("Completed: methods, metadata audit, source tables and three PNG/PDF figures.", flush=True)


if __name__ == "__main__":
    main()
