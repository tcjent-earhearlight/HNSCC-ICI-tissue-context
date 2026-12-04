#!/usr/bin/env python3
"""Verify fixed-signature scores from 34 raw H5 libraries, one at a time.

No RDS, clustering, integration, or whole-transcriptome normalization is run.
Only the fixed signature rows are transformed; all outputs stay in OUT.
"""
from pathlib import Path
import hashlib
import json
import gc
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
md=pd.read_csv(ROOT/"data/GSE301741/gse301741_seurat_metadata_full.csv",low_memory=False)
md=md.rename(columns={md.columns[0]:"cell_id"})
old=pd.read_csv(ROOT/"results/gse301741_seurat_response/S02_patient_timepoint_scores.csv")
coverage=pd.read_csv(ROOT/"results/gse301741_seurat_response/S01_signature_gene_coverage.csv")
signatures={r.signature:r.present_genes.split(";") for r in coverage.itertuples()}
scores=[]; libraries=[]; missing=[]
for sample,m in md.groupby("sample",sort=True):
    sample_id=sample.split("-",1)[1]
    files=list((ROOT/"data/GSE301741/raw").glob(f"*_{sample_id}_filtered_feature_bc_matrix.h5"))
    assert len(files)==1,(sample,files)
    path=files[0]
    with h5py.File(path,"r") as f:
        g=f["matrix"]
        genes=np.array([x.decode().upper() for x in g["features/name"][:]])
        barcodes={x.decode():i for i,x in enumerate(g["barcodes"][:])}
        n_metadata=len(m)
        found=m.cell_id.map(lambda x:x.split("-P",1)[0] in barcodes)
        missing.extend(m.loc[~found,["cell_id","Patient","treatment","Refined_Celltype"]].assign(sample=sample).to_dict("records"))
        m=m.loc[found].copy()
        indices=np.array([barcodes[x.split("-P",1)[0]] for x in m.cell_id])
        matrix=sparse.csc_matrix((g["data"][:],g["indices"][:],g["indptr"][:]),shape=tuple(g["shape"][:]))
        totals=np.asarray(matrix.sum(axis=0)).ravel()[indices].astype(float)
        assert np.all(totals>0)
        row=m[["cell_id","Patient","treatment","outcome","Refined_Celltype"]].copy()
        for signature,defined in signatures.items():
            selected=np.flatnonzero(np.isin(genes,defined))
            assert len(selected)==len(defined),(sample,signature,len(selected),len(defined))
            block=matrix[selected,:][:,indices].toarray().astype(float)
            row[signature]=np.log1p(block/totals*1e4).mean(axis=0)
        libraries.append(dict(sample=sample,raw_file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),metadata_cells=n_metadata,matched_barcodes=len(indices),nCount_exact_matches=int((totals==m.nCount_RNA.to_numpy()).sum()),nCount_max_abs_error=float(np.max(np.abs(totals-m.nCount_RNA.to_numpy()))),raw_noninteger_values=int(np.count_nonzero(matrix.data!=np.floor(matrix.data)))))
        scores.append(row)
    del matrix,block
    gc.collect()
    print(f"Verified raw library {len(libraries)}/34: {sample}, {len(m)} matched cells",flush=True)
cells=pd.concat(scores,ignore_index=True)
assert cells.cell_id.is_unique
checks=[]; wide=old[["Patient","treatment","outcome","response_group"]].copy()
for lineage,labels in {"malignant":["Cancer cell"],"cd8":["CD8"],"fibroblast":["Fibroblast","Myofibroblast"]}.items():
    d=cells[cells.Refined_Celltype.isin(labels)]
    summary=d.groupby(["Patient","treatment"])[list(signatures)].mean()
    summary["n_cells"]=d.groupby(["Patient","treatment"]).size()
    summary=summary.add_prefix(lineage+"_").reset_index()
    wide=wide.merge(summary,on=["Patient","treatment"],validate="one_to_one")
for row in wide.itertuples():
    previous=old[old.Patient.eq(row.Patient)&old.treatment.eq(row.treatment)].iloc[0]
    for lineage in ("malignant","cd8","fibroblast"):
        for metric in signatures:
            key=lineage+"_"+metric
            value=getattr(row,key); expected=previous[key]
            n=getattr(row,lineage+"_n_cells")
            checks.append(dict(Patient=row.Patient,treatment=row.treatment,lineage=lineage,metric=metric,n_matched_cells=n,n_metadata_cells=previous[lineage+"_n_cells"],complete_lineage=n==previous[lineage+"_n_cells"],raw_single_log_score=value,existing_score=expected,abs_error=abs(value-expected),agrees=bool(np.isclose(value,expected,rtol=1e-8,atol=1e-10))))
checks=pd.DataFrame(checks); lib=pd.DataFrame(libraries)
checks.to_csv(OUT/"normalization_all_raw_comparisons.csv",index=False)
lib.to_csv(OUT/"normalization_all_raw_libraries.csv",index=False)
wide.to_csv(OUT/"gse301741_raw_matched_subset_patient_scores.csv",index=False)
pd.DataFrame(missing).to_csv(OUT/"normalization_raw_missing_barcodes.csv",index=False)
complete=checks[checks.complete_lineage]
summary=dict(n_libraries=len(lib),n_cells=len(cells),n_metadata_cells=len(md),n_missing_barcodes=len(missing),n_matched_barcodes=int(lib.matched_barcodes.sum()),nCount_exact_matches=int(lib.nCount_exact_matches.sum()),n_patient_timepoints=len(wide),n_score_comparisons=len(checks),n_complete_lineage_comparisons=len(complete),n_complete_lineage_agreements=int(complete.agrees.sum()),max_abs_error_complete=float(complete.abs_error.max()),interpretation="Raw-count single log1p(CP10K) reconstruction; incomplete lineage comparisons must not be treated as equal-population tests; no Seurat object loaded")
(OUT/"normalization_all_raw_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
print(json.dumps(summary,indent=2),flush=True)
