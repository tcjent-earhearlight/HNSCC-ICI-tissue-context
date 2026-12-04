"""Independent rank-AUC and transformation checks for the V5 manuscript."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata

OUT = Path(__file__).resolve().parent
V4 = OUT.parent / "project_review_v4"
checks = []


def check(name, error, tolerance=1e-9):
    checks.append({"check": name, "absolute_error": float(error), "tolerance": tolerance, "passed": bool(error < tolerance)})


def auc(x, y):
    x, y = np.asarray(x), np.asarray(y)
    n = int(y.sum())
    return (rankdata(x)[y == 1].sum() - n * (n + 1) / 2) / (n * (len(x) - n))


def main():
    tests = pd.read_csv(V4 / "bulk/response_tests.csv")
    for dataset in ["GSE159067", "HRA015910"]:
        patients = pd.read_csv(V4 / f"bulk/{dataset}_patient_scores.csv")
        for r in tests.loc[tests.dataset == dataset].itertuples():
            pair = patients[[r.module, r.endpoint]].dropna()
            check(f"{dataset}_{r.endpoint}_{r.module}_rank_auc", abs(auc(pair[r.module], pair[r.endpoint]) - r.auc))
    p = pd.read_csv(OUT / "spatial/patient_source.csv")
    c = pd.read_csv(OUT / "spatial/patient_compartment_source.csv")
    assert p.patient.is_unique and len(p) == 33 and len(c) == 66
    assert p.ORR.sum() == 9 and p.DCR.sum() == 14
    assert c.groupby("patient").compartment.nunique().eq(2).all()
    for protein in ["CD8", "GZMA", "GZMB"]:
        expected = (c[protein] - c[protein].mean()) / c[protein].std(ddof=1)
        check(f"pooled_66_z_{protein}", np.max(np.abs(expected - c["z_" + protein])))
    cyto = c[["z_CD8", "z_GZMA", "z_GZMB"]].mean(axis=1)
    check("cyto_mean_of_three_proteins", np.max(np.abs(cyto - c.cyto)))
    check("spatial_overall", np.max(np.abs((p.cyto_Tumour + p.cyto_TME) / 2 - p.cyto_mean)))
    check("spatial_contrast", np.max(np.abs(p.cyto_Tumour - p.cyto_TME - p.cyto_contrast)))
    a = pd.read_csv(OUT / "spatial/results_auc.csv")
    for r in a.loc[a.scope == "primary_median"].itertuples():
        check(f"spatial_{r.endpoint}_{r.score}_rank_auc", abs(auc(p[r.score], p[r.endpoint]) - r.auc))
    firth = pd.read_csv(OUT / "spatial/results_firth_primary_early.csv")
    rv = pd.read_csv(OUT / "spatial/firth_independent_R.csv")
    for r in firth.itertuples():
        row = rv.loc[(rv.endpoint == r.endpoint) & (rv.term == r.term)].iloc[0]
        check(f"Firth_{r.endpoint}_{r.term}_independent_R_beta", abs(r.beta_per_sd - row.beta_R), 2e-6)
        check(f"Firth_{r.endpoint}_{r.term}_profile_low", abs(r.beta_ci_low - row.beta_ci_low_R), 1e-6)
        check(f"Firth_{r.endpoint}_{r.term}_profile_high", abs(r.beta_ci_high - row.beta_ci_high_R), 1e-6)
    pd.DataFrame(checks).to_csv(OUT / "independent_numeric_checks.csv", index=False)
    assert all(r["passed"] for r in checks), [r for r in checks if not r["passed"]]
    (OUT / "independent_numeric_validation.json").write_text(json.dumps({"checks": len(checks), "passed": True}, indent=2))
    print(f"{len(checks)} independent calculation checks passed")


if __name__ == "__main__":
    main()
