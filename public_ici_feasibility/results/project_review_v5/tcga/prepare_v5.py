"""Prepare locked V5 cohort, fixed definitions, and clinical association tables."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
V4 = ROOT / "results/project_review_v4"
DATA = ROOT / "data/TCGA_HNSC/tcga_hnsc_xena"
PRIMARY = ["AP", "CYT", "ECM", "Combo"]
SITES = ["Oral cavity", "Oropharynx", "Larynx", "Hypopharynx"]
COLORS = {"AP": "#2F6F9F", "CYT": "#6F8F4E", "ECM": "#D98C30", "Combo": "#B95C70"}


def save(d, name):
    d.to_csv(OUT / name, index=False, float_format="%.15g")


def hid(s):
    return "HNSC_V4_" + hashlib.sha256(s.encode()).hexdigest()[:12]


def hashfile(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def z(d, ddof=0):
    return (d-d.mean())/d.std(ddof=ddof)


def prepare():
    input_paths = [DATA / "HiSeqV2.gz", DATA / "HNSC_clinicalMatrix", DATA / "HNSC_survival.txt",
                   V4 / "bulk_score_definitions.json", V4 / "bulk/cross_platform_shared_genes.csv",
                   V4 / "tcga/patient_scores.csv", V4 / "tcga/selected_gene_expression.csv",
                   V4 / "tcga/run_tcga_v4.py"]
    hashes = {str(p.relative_to(ROOT)): hashfile(p) for p in input_paths}
    (OUT / "input_hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")
    with gzip.open(DATA / "HiSeqV2.gz", "rt") as handle:
        samples = handle.readline().rstrip().split("\t")[1:]
    samples = [s for s in samples if s.split("-")[3][:2] == "01"]
    assert len(samples) == len(set(s[:12] for s in samples)) == 520
    c = pd.read_csv(DATA / "HNSC_clinicalMatrix", sep="\t", dtype=str).set_index("sampleID")
    s = pd.read_csv(DATA / "HNSC_survival.txt", sep="\t", dtype=str).set_index("sample")
    assert c.index.is_unique and s.index.is_unique
    m = c.loc[samples].copy()
    assert m.sample_type.eq("Primary Tumor").all()
    pid = pd.Series([i[:12] for i in samples], index=samples)
    assert m._PATIENT.eq(pid).all() and m.bcr_patient_barcode.eq(pid).all()
    assert s.loc[samples, "_PATIENT"].eq(pid).all()
    m["patient_id"] = pid.map(hid)
    m = m.set_index("patient_id")
    d = pd.read_csv(V4 / "tcga/patient_scores.csv").set_index("patient_id")
    e = pd.read_csv(V4 / "tcga/selected_gene_expression.csv").set_index("patient_id")
    assert d.index.is_unique and set(d.index) == set(m.index) == set(e.index)
    d = d.loc[m.index]
    e = e.loc[m.index]
    sv = s.loc[samples].copy()
    sv.index = m.index
    for ep in ["OS", "PFI", "DSS"]:
        for new, raw in [(ep+"_event", ep), (ep+"_time_days", ep+".time")]:
            v = pd.to_numeric(sv[raw], errors="coerce")
            np.testing.assert_allclose(d[new], v, equal_nan=True)
    definition = json.loads((V4 / "bulk_score_definitions.json").read_text())
    genes = definition["genes"]
    cross = pd.read_csv(V4 / "bulk/cross_platform_shared_genes.csv").set_index("module")
    gz = z(e)
    result = pd.DataFrame(index=d.index)
    coverage = []
    for score, module in [("AP", "AP"), ("CYT", "Cytotoxic"), ("ECM", "ECM")]:
        for suffix, gene_list in [("", genes[module]), ("_common", cross.loc[module, "genes"].split(";"))]:
            assert all(g in e for g in gene_list)
            result[score+suffix] = gz[gene_list].mean(axis=1)
            coverage.append({"score": score+suffix, "genes": ";".join(gene_list), "n_genes": len(gene_list),
                             "definition_source": "V4 bulk_score_definitions.json" if not suffix else "V4 bulk/cross_platform_shared_genes.csv"})
    for score, module in [("AP", "AP"), ("CYT", "Cytotoxic")]:
        for suffix, gl in [("_no_shared", genes[module+"_no_shared"]),
                           ("_common_no_shared", [g for g in cross.loc[module, "genes"].split(";")
                                                  if g not in ["IFNG", "CXCL9", "CXCL10"]])]:
            result[score+suffix] = gz[gl].mean(axis=1)
            coverage.append({"score": score+suffix, "genes": ";".join(gl), "n_genes": len(gl),
                             "definition_source": "V4 fixed genes; IFNG/CXCL9/CXCL10 removed from both sets"})
    for suffix in ["", "_common"]:
        mz = z(result[[x+suffix for x in ["AP", "CYT", "ECM"]]])
        result["Combo"+suffix] = (mz.iloc[:, 0]+mz.iloc[:, 1]-mz.iloc[:, 2])/3
    result["Combo_legacy"] = (result.AP+result.CYT-result.ECM)/3
    result["PTPRC"] = gz.PTPRC
    reconcile = []
    for new, old in [("AP", "AP_original"), ("CYT", "CYT_original"), ("ECM", "ecm_stromal_exclusion"),
                     ("Combo_legacy", "activation_minus_ecm"), ("AP_no_shared", "AP_no_shared"),
                     ("CYT_no_shared", "CYT_no_shared")]:
        diff = float((result[new]-d[old]).abs().max())
        assert diff < 1e-10
        reconcile.append({"v5": new, "v4": old, "max_abs_difference": diff})
    save(pd.DataFrame(reconcile), "v4_score_reconciliation.csv")
    save(pd.DataFrame(coverage), "gene_definitions.csv")
    scales = []
    for score in result.columns.tolist():
        scales.append({"score": score, "mean_520": result[score].mean(),
                       "sd_population_520": result[score].std(ddof=0), "sd_sample_520": result[score].std(ddof=1)})
        result[score+"_z"] = z(result[score], ddof=1)
    save(pd.DataFrame(scales), "score_scaling.csv")
    for col in ["site", "p16_status", "hpv_ish_status", "OS_event", "OS_time_days", "PFI_event", "PFI_time_days", "DSS_event", "DSS_time_days"]:
        result[col] = d[col]
    site_map = {x: "Oral cavity" for x in ["Oral Cavity", "Oral Tongue", "Alveolar Ridge", "Floor of mouth", "Buccal Mucosa", "Hard Palate", "Lip"]}
    site_map.update({x: "Oropharynx" for x in ["Oropharynx", "Tonsil", "Base of tongue"]})
    site_map.update(Larynx="Larynx", Hypopharynx="Hypopharynx")
    result["site4"] = result.site.map(site_map)
    assert result.site4.notna().all() and result.site4.eq("Larynx").sum() == 116
    result["age"] = pd.to_numeric(m.age_at_initial_pathologic_diagnosis, errors="coerce")
    result["age10"] = result.age/10
    result["sex"] = m.gender.map({"FEMALE": "Female", "MALE": "Male"})
    result["clinical_stage_raw"] = m.clinical_stage
    stage_map = {"Stage I": "I-II", "Stage II": "I-II", "Stage III": "III", "Stage IVA": "IV", "Stage IVB": "IV", "Stage IVC": "IV"}
    result["stage3"] = m.clinical_stage.map(stage_map)
    result["stage2"] = result.stage3.map({"I-II": "I-II", "III": "III-IV", "IV": "III-IV"})
    result["clinical_N_raw"] = m.clinical_N
    result["node_positive"] = m.clinical_N.map({"N0": 0, **{x: 1 for x in ["N1", "N2", "N2a", "N2b", "N2c", "N3"]}})
    result["clinical_T_raw"] = m.clinical_T
    result["T4"] = m.clinical_T.map({"T1": "T1", "T2": "T2", "T3": "T3", "T4": "T4", "T4a": "T4", "T4b": "T4"})
    result["smoking_code"] = m.tobacco_smoking_history
    result["smoking"] = m.tobacco_smoking_history.map({"1": "Never", "2": "Ever", "3": "Ever", "4": "Ever", "5": "Ever"})
    assert set(m.tobacco_smoking_history.dropna()).issubset(set("12345"))
    result["p16_binary"] = result.p16_status.map({"Positive": 1, "Negative": 0})
    result["ish_binary"] = result.hpv_ish_status.map({"Positive": 1, "Negative": 0})
    attempt = json.loads((OUT / "hpv_annotation_attempt.json").read_text()) if (OUT / "hpv_annotation_attempt.json").exists() else {"status": "not_available"}
    result["molecular_hpv_status"] = "Missing"
    if attempt["status"] == "retrieved_and_validated":
        hpv = pd.read_csv(OUT / "sources/data_clinical_patient.txt", sep="\t", comment="#")
        hpv["patient_id"] = hpv.PATIENT_ID.map(hid)
        calls = hpv.set_index("patient_id").HPV_STATUS.map({"HPV+": "Positive", "HPV-": "Negative"})
        result["molecular_hpv_status"] = calls.reindex(result.index).fillna("Missing")
        match = hpv.patient_id.isin(result.index)
        attempt.update(matched_primary_n=int(match.sum()), unmatched_published_n=int((~match).sum()),
                       matched_positive_n=int(result.molecular_hpv_status.eq("Positive").sum()),
                       matched_negative_n=int(result.molecular_hpv_status.eq("Negative").sum()))
        (OUT / "hpv_annotation_attempt.json").write_text(json.dumps(attempt, indent=2)+"\n")
        save(result[["molecular_hpv_status", "p16_status", "hpv_ish_status", "site4"]].reset_index(), "hpv_annotation_match.csv")
    result["molecular_binary"] = result.molecular_hpv_status.map({"Positive": 1, "Negative": 0})
    result["clinical_complete"] = result[["age10", "sex", "stage3", "site4", "smoking"]].notna().all(axis=1)
    result["node_clinical_complete"] = result[["age10", "sex", "T4", "site4", "smoking", "node_positive"]].notna().all(axis=1)
    for ep in ["OS", "PFI", "DSS"]:
        result[ep+"_eligible"] = result[ep+"_event"].isin([0, 1]) & result[ep+"_time_days"].gt(0) & np.isfinite(result[ep+"_time_days"])
    result.index.name = "patient_id"
    save(result.reset_index(), "patient_scores_clinical.csv")
    save(pd.DataFrame([{"raw_site": k, "site4": v, "n": int(result.site.eq(k).sum())} for k, v in site_map.items()]), "site_mapping.csv")
    statuses = []
    for field in ["clinical_stage_raw", "stage3", "clinical_N_raw", "T4", "sex", "smoking_code", "smoking"]:
        for value, n in result[field].fillna("Missing").value_counts().items():
            statuses.append({"field": field, "value": value, "n": n})
    save(pd.DataFrame(statuses), "clinical_dictionary_counts.csv")
    missing = []
    for site in ["All HNSC"]+SITES:
        sub = result if site == "All HNSC" else result[result.site4.eq(site)]
        for field in ["p16_status", "hpv_ish_status", "molecular_hpv_status"]:
            for status in ["Positive", "Negative", "Missing"]:
                missing.append({"site": site, "assay": field, "status": status,
                                "n": int(sub[field].eq(status).sum()), "total": len(sub)})
    save(pd.DataFrame(missing), "hpv_missingness_by_site.csv")
    audit = []
    for cohort in ["All HNSC"]+SITES:
        sub = result if cohort == "All HNSC" else result[result.site4.eq(cohort)]
        for ep in ["OS", "PFI", "DSS"]:
            for cc in [False, True]:
                use = sub[sub[ep+"_eligible"] & (sub.clinical_complete if cc else True)]
                audit.append({"cohort": cohort, "endpoint": ep, "clinical_complete_only": cc,
                              "cohort_n": len(sub), "n": len(use), "events": int(use[ep+"_event"].sum()),
                              "excluded_n": len(sub)-len(use)})
    save(pd.DataFrame(audit), "endpoint_eligibility.csv")
    for field in ["p16_status", "hpv_ish_status"]:
        save(pd.crosstab(result.molecular_hpv_status, result[field]).reset_index(), "molecular_vs_"+field+".csv")
    dictionary = {"1": "Never: lifetime fewer than 100 cigarettes", "2": "Ever: current smoking",
                  "3": "Ever: quit more than 15 years ago", "4": "Ever: quit within 15 years",
                  "5": "Ever: former smoking, quitting duration unspecified"}
    save(pd.DataFrame([{"code": code, "interpretation": label,
                        "n": int(result.smoking_code.eq(code).sum())} for code, label in dictionary.items()]), "smoking_dictionary.csv")
    endpoint = result[result.DSS_eligible]
    competing = endpoint[endpoint.OS_event.eq(1) & endpoint.DSS_event.eq(0)]
    assert competing.DSS_time_days.eq(competing.OS_time_days).all()
    audit_record = {"primary_n": 520, "larynx_n": 116, "patient_duplicates": 0,
        "stage_choice": "I-II / III / IV categorical, not ordinal Cox covariate",
        "clinical_complete_n": int(result.clinical_complete.sum()),
        "DSS_other_deaths_censored_n": len(competing),
        "OS_deaths_with_unknown_DSS_n": int((result.OS_event.eq(1)&result.DSS_event.isna()).sum()),
        "combo_correction": "Main Combo=(population-z(AP)+population-z(CYT)-population-z(ECM))/3, as V4 bulk. Legacy raw-module combo is sensitivity only.",
        "combo_legacy_spearman": float(stats.spearmanr(result.Combo, result.Combo_legacy).statistic),
        "colors": COLORS, "fixed_score_sd_reference": "520 patients, sample SD ddof=1 for effect sizes",
        "smoking_source": "https://gdc.cancer.gov/system/files/public/file/Bladder%20Enrollment%20Form.pdf#page=5",
        "smoking_head_neck_crosscheck": "https://gdc.cancer.gov/system/files/public/file/Head%20and%20Neck%20Enrollment%20Form.pdf#page=7"}
    (OUT / "cohort_summary.json").write_text(json.dumps(audit_record, indent=2)+"\n")
    print(json.dumps(audit_record, indent=2), flush=True)
    return result


def clinical_associations(d):
    summaries, tests = [], []
    for grouping in ["stage3", "node_positive", "site4"]:
        sub = d[d[grouping].notna()]
        for score in ["AP", "CYT", "ECM"]:
            groups = [v[score+"_z"].to_numpy() for _, v in sub.groupby(grouping)]
            h, p = stats.kruskal(*groups)
            tests.append({"grouping": grouping, "score": score, "n": len(sub), "groups": len(groups),
                          "test": "Kruskal-Wallis", "statistic": h, "p": p})
            for key, group in sub.groupby(grouping):
                v = group[score+"_z"]
                summaries.append({"grouping": grouping, "group": key, "score": score, "n": len(group),
                                  "median": v.median(), "q25": v.quantile(.25), "q75": v.quantile(.75)})
    t = pd.DataFrame(tests)
    t["q_bh_3_scores"] = t.groupby("grouping").p.transform(lambda x: multipletests(x, method="fdr_bh")[1])
    save(t, "clinical_rank_tests.csv")
    save(pd.DataFrame(summaries), "clinical_score_distributions.csv")


def coupling(d):
    rows = []
    for cohort, sub in [("All HNSC", d), ("Larynx", d[d.site4.eq("Larynx")])]:
        for suffix in ["", "_no_shared", "_common", "_common_no_shared"]:
            ranked = sub[["AP"+suffix, "CYT"+suffix, "PTPRC"]].rank().to_numpy()
            for adjust in [False, True]:
                xy = ranked[:, :2]
                if adjust:
                    design = np.column_stack([np.ones(len(sub)), ranked[:, 2]])
                    xy = xy-design@np.linalg.lstsq(design, xy, rcond=None)[0]
                r = np.corrcoef(xy.T)[0, 1]
                df = len(sub)-2-int(adjust)
                p = 2*stats.t.sf(abs(r)*np.sqrt(df/(1-r*r)), df)
                rows.append({"cohort": cohort, "definition": suffix or "Full", "PTPRC_adjusted": adjust,
                             "n": len(sub), "rho": r, "p_approx": p})
    save(pd.DataFrame(rows), "composition_coupling.csv")


if __name__ == "__main__":
    frame = prepare()
    clinical_associations(frame)
    coupling(frame)
    print("V5 patient data and clinical descriptive tables written.", flush=True)
