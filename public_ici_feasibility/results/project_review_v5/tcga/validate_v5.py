"""Independent numerical checks of saved R fits and locked data definitions."""
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.duration.hazard_regression import PHReg

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
d = pd.read_csv(OUT / "patient_scores_clinical.csv")
manifest = pd.read_csv(OUT / "validation_manifest.csv")
stratified_manifest = OUT / "validation_site_stratified_manifest.csv"
if stratified_manifest.exists():
    manifest = pd.concat([manifest, pd.read_csv(stratified_manifest)], ignore_index=True)
results = []
for _, row in manifest.iterrows():
    frame = pd.read_csv(OUT / row.path)
    columns = [c for c in frame if c not in ["patient_id", "time", "event", "site_stratum"]]
    x = frame[columns].to_numpy(dtype=float)
    j = columns.index("score_z")
    if row.family in ["cox", "cox_stratified"]:
        strata = frame.site_stratum if row.family == "cox_stratified" else None
        model = PHReg(frame.time, x, status=frame.event, strata=strata, ties="efron")
        fit = model.fit(disp=0, maxiter=200)
        beta, se = fit.params[j], fit.bse[j]
    else:
        fit = sm.GLM(frame.event, x, family=sm.families.Binomial()).fit()
        beta, se = np.asarray(fit.params)[j], np.asarray(fit.bse)[j]
    db, ds = abs(beta-row.log_effect), abs(se-row.se)
    assert db < 1e-7 and ds < 1e-7
    assert len(frame) == row.n and frame.event.sum() == row.events
    results.append({"model_id": row.model_id, "family": row.family, "n": len(frame),
                    "events": int(frame.event.sum()), "r_log_effect": row.log_effect,
                    "python_log_effect": beta, "r_se": row.se, "python_se": se,
                    "abs_beta_difference": db, "abs_se_difference": ds, "passed": True})
pd.DataFrame(results).to_csv(OUT / "independent_validation.csv", index=False)
assert len(d) == 520 and d.patient_id.is_unique
assert d.site4.value_counts().to_dict() == {"Oral cavity": 315, "Larynx": 116, "Oropharynx": 79, "Hypopharynx": 10}
assert d.stage3.value_counts().to_dict() == {"IV": 283, "I-II": 118, "III": 105}
np.testing.assert_allclose(d.Combo, (stats.zscore(d.AP)+stats.zscore(d.CYT)-stats.zscore(d.ECM))/3, atol=1e-12)
np.testing.assert_allclose(d.Combo_legacy, (d.AP+d.CYT-d.ECM)/3, atol=1e-12)
coverage = pd.read_csv(OUT / "gene_definitions.csv").set_index("score")
assert coverage.loc[["AP_common", "CYT_common", "ECM_common"], "n_genes"].tolist() == [6, 8, 11]
node = pd.read_csv(OUT / "node_logistic.csv")
assert not node.formula.str.contains("stage").any()
assert node[node.adjustment.eq("clinical")].formula.str.contains("T4").all()
for csv in OUT.glob("*.csv"):
    assert not re.search(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}", csv.read_text())
hashes = json.loads((OUT / "input_hashes.json").read_text())
for path, expected in hashes.items():
    assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected
record = {"independent_fits_passed": len(results), "cox_fits": sum(x["family"].startswith("cox") for x in results),
          "site_stratified_cox_fits": sum(x["family"] == "cox_stratified" for x in results),
          "logistic_fits": sum(x["family"] == "logistic" for x in results),
          "max_abs_beta_difference": max(x["abs_beta_difference"] for x in results),
          "max_abs_se_difference": max(x["abs_se_difference"] for x in results),
          "fixed_cohort_and_score_formula_checks_passed": True, "node_models_exclude_total_stage": True,
          "V4_and_original_input_hashes_unchanged": True, "no_public_barcodes_in_derived_tables": True}
(OUT / "numeric_validation.json").write_text(json.dumps(record, indent=2)+"\n")
print(json.dumps(record, indent=2))
