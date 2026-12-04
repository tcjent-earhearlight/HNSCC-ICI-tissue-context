"""Reproduce fixed HRA scores and quantify unresolved expression-scale sensitivity."""
from pathlib import Path
import gzip
import hashlib
import json
import re
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
V4 = OUT.parent / "project_review_v4"
DEST = OUT / "hra"
DEST.mkdir(exist_ok=True)
GENES = json.loads((V4 / "bulk_score_definitions.json").read_text())["genes"]
PRIMARY = ["AP", "Cytotoxic", "ECM", "Activation_minus_ECM", "CPS"]
COLORS = ["#2F6F9F", "#6F8F4E", "#D98C30", "#B95C70", "#6F7782"]
AUTHOR = Path("/path/to/authorized_hypopharyngeal")


def standardize(x):
    return (x - x.mean()) / x.std(ddof=0).replace(0, np.nan)


def score(expr):
    z = standardize(expr.T)
    s = pd.DataFrame({k: z.loc[:, [g for g in GENES[k] if g in z]].mean(axis=1)
                      for k in ["AP", "Cytotoxic", "ECM"]})
    zz = standardize(s)
    s["Activation_minus_ECM"] = (zz.AP + zz.Cytotoxic - zz.ECM) / 3
    return s


def auc_ci(y, x):
    p, n = x[y == 1], x[y == 0]
    w = (p[:, None] > n).astype(float) + 0.5 * (p[:, None] == n)
    rng = np.random.default_rng(20261007)
    wp = rng.multinomial(len(p), np.ones(len(p)) / len(p), size=5000) / len(p)
    wn = rng.multinomial(len(n), np.ones(len(n)) / len(n), size=5000) / len(n)
    boot = np.einsum("bi,ij,bj->b", wp, w, wn)
    return float(w.mean()), *np.quantile(boot, [0.025, 0.975]).tolist()


def main():
    symbols = set(sum([GENES[k] for k in ["AP", "Cytotoxic", "ECM"]], []))
    mapping = {}
    gtf = ROOT / "data/references/gencode.v44.basic.annotation.gtf.gz"
    with gzip.open(gtf, "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            a = line.split("\t")
            if len(a) > 8 and a[2] == "gene":
                gid = re.search(r'gene_id "([^"]+)"', a[8])
                gene = re.search(r'gene_name "([^"]+)"', a[8])
                if gid and gene and gene[1] in symbols:
                    mapping[gid[1].split(".")[0]] = gene[1]
    raw_path = AUTHOR / "60例_processed_bulk_RNAseq_matrix_R17.csv"
    clin_path = AUTHOR / "60例_clinical_response_table_R17.xlsx"
    blocks = []
    raw_count = 0
    for block in pd.read_csv(raw_path, chunksize=5000):
        raw_count += len(block)
        block["symbol"] = block.GeneUID.str.split(".").str[0].map(mapping)
        blocks.append(block.loc[block.symbol.notna()].drop(columns="GeneUID"))
    expression = pd.concat(blocks).groupby("symbol").median()
    clinical = pd.read_excel(clin_path, sheet_name="Clinical_response").set_index("Expression_Sample_ID")
    assert clinical.index.is_unique and set(expression.columns) == set(clinical.index)
    y = clinical.Response.map({"R": 1, "NR": 0})
    assert len(y) == 60 and y.sum() == 17 and y.notna().all()
    prior = pd.read_csv(V4 / "bulk/HRA015910_patient_scores.csv")
    assert prior.sample_id.tolist() == [f"HRA{i+1:03}" for i in range(60)]
    for field in ["Response", "Age", "CPS_Score"]:
        assert prior[field].tolist() == clinical[field].tolist(), field
    prior.index = clinical.index
    rows, checks, export = [], [], []
    for version, data in [("V4_log2_plus1", np.log2(expression + 1)), ("As_provided_sensitivity", expression)]:
        s = score(data).reindex(clinical.index)
        s["CPS"] = pd.to_numeric(clinical.CPS_Score, errors="raise")
        for module in PRIMARY:
            x = s[module].to_numpy()
            auc, lo, hi = auc_ci(y.to_numpy(), x)
            independent = float(roc_auc_score(y, x))
            rank_auc = float((rankdata(x)[y.to_numpy() == 1].sum() - 17 * 18 / 2) / (17 * 43))
            assert abs(auc - independent) < 1e-12 and abs(auc - rank_auc) < 1e-12
            checks.append({"version": version, "module": module, "auc_pairwise": auc, "auc_sklearn": independent, "auc_rank": rank_auc})
            if version == "V4_log2_plus1":
                diff = float((s[module] - prior.loc[s.index, module]).abs().max())
                assert diff < 1e-9, (module, diff)
                checks[-1]["max_abs_score_difference_from_V4"] = diff
            rows.append({"version": version, "module": module, "n": 60, "R": 17, "NR": 43, "auc": auc, "ci_low": lo, "ci_high": hi})
        # Only pseudonymous derived records enter the manuscript package.
        s.insert(0, "patient_id", [f"HRA_V5_{hashlib.sha256(str(x).encode()).hexdigest()[:10]}" for x in s.index])
        s["R_author"] = y.to_numpy()
        s["version"] = version
        export.append(s.reset_index(drop=True))
    result = pd.DataFrame(rows)
    result.to_csv(DEST / "expression_scale_sensitivity.csv", index=False)
    pd.DataFrame(checks).to_csv(DEST / "independent_checks.csv", index=False)
    pd.concat(export).to_csv(DEST / "patient_scores.csv", index=False)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6.0, 4.0), layout="constrained")
    for i, (module, color) in enumerate(zip(PRIMARY, COLORS)):
        for version, shift, marker in [("V4_log2_plus1", -.13, "o"), ("As_provided_sensitivity", .13, "s")]:
            r = result.loc[(result.version == version) & (result.module == module)].iloc[0]
            ax.errorbar(r.auc, i + shift, xerr=[[r.auc-r.ci_low], [r.ci_high-r.auc]], fmt=marker,
                        color=color, markerfacecolor=color if marker == "o" else "white", capsize=2, markersize=5)
    ax.axvline(.5, color="#888888", ls="--", lw=.8)
    ax.set(xlim=(.25, 1), yticks=range(5), yticklabels=["IFN / AP-associated", "Cytotoxic / inflamed", "Broad remodeling", "Activation - ECM", "PD-L1 CPS"], xlabel="AUC (95% patient-bootstrap CI)", title="HPSCC: expression-scale sensitivity\nAuthor R/NR, 17/43; endpoint identity not imputed")
    ax.invert_yaxis()
    for marker, label, fill in [("o", "V4 log2(x+1)", "#555555"), ("s", "As-provided sensitivity", "white")]:
        ax.plot([], [], marker, color="#555555", markerfacecolor=fill, label=label)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.23), ncol=2, frameon=False, fontsize=8)
    for ext in ["png", "pdf"]:
        fig.savefig(DEST / f"HRA_scale_sensitivity.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    summary = {"raw_gene_rows": raw_count, "mapped_requested_symbols": len(expression), "patients": 60,
               "author_R": 17, "author_NR": 43, "V4_scores_reproduced": True,
               "endpoint_identity_verified": False, "expression_units_verified": False,
               "interpretation": "Alternative preprocessing is sensitivity only; it cannot establish FPKM or the author endpoint."}
    (DEST / "verification.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
