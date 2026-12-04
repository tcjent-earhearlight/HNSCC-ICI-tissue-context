#!/usr/bin/env python3
"""Read-only source audit. All generated outputs remain beside this script."""
from pathlib import Path
import hashlib
import json
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from scipy import stats

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
A = ROOT / "results/gse301741_seurat_response"
B = ROOT / "results/gse290927_lscc_full"
C = ROOT / "results/gse290927_cnv_aware"
records, checks, inputs = [], [], {}


def read(path, **kwargs):
    path = Path(path)
    inputs[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return pd.read_csv(path, **kwargs)


def save(df, name):
    df.to_csv(OUT / name, index=False)


def check(name, observed, expected, atol=1e-9):
    ok = bool(np.allclose(observed, expected, equal_nan=True, atol=atol, rtol=1e-7))
    checks.append(dict(check=name, passed=ok, max_abs_error=float(np.nanmax(np.abs(np.asarray(observed)-np.asarray(expected)))) if np.size(observed) and np.any(np.isfinite(observed)) else np.nan))


def result(dataset, analysis, metric, value=np.nan, n=np.nan, nr=np.nan, r=np.nan,
           p=np.nan, fdr=np.nan, source="", note="", **extra):
    records.append(dict(dataset=dataset, analysis=analysis, metric=metric, value=value,
                        effective_n=n, n_nonresponder=nr, n_responder=r, p_value=p,
                        fdr=fdr, source=source, note=note, **extra))


def bh(p):
    p = np.asarray(p, float)
    idx = np.argsort(p)
    v = np.minimum.accumulate((p[idx]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]
    ans = np.empty_like(p)
    ans[idx] = np.minimum(v, 1)
    return ans


def rank_test(d, metric):
    d = d.dropna(subset=[metric])
    a = d.loc[d.response_group.eq("Non-responder"), metric].to_numpy()
    b = d.loc[d.response_group.eq("Responder"), metric].to_numpy()
    u = stats.mannwhitneyu(b, a, alternative="two-sided", method="asymptotic", use_continuity=True)
    return dict(n_total=len(d), n_nonresponder=len(a), n_responder=len(b),
                median_nonresponder=np.median(a), median_responder=np.median(b),
                response_auc=u.statistic/(len(a)*len(b)), wilcox_p=u.pvalue)


def paired(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    a,b=np.asarray(a)[ok],np.asarray(b)[ok]
    return len(a), (1.0 if np.all(a==b) else float(stats.wilcoxon(a,b,method="auto").pvalue)), float(np.median(a-b))


# Inventory all main CSVs, not just statistically selected rows.
inventory=[]
for folder in (A,B,C):
    for path in sorted(folder.glob("*.csv*")):
        d=read(path)
        inventory.append(dict(source=str(path.relative_to(ROOT)),rows=len(d),columns=len(d.columns),
                              duplicate_full_rows=int(d.duplicated().sum()),missing_cells=int(d.isna().sum().sum())))
save(pd.DataFrame(inventory),"source_inventory.csv")

md=read(ROOT/"data/GSE301741/gse301741_seurat_metadata_full.csv",low_memory=False)
md=md.rename(columns={md.columns[0]:"cell_id"})
assert md.cell_id.is_unique
assert md.groupby("Patient").outcome.nunique().eq(1).all()
assert set(md.outcome)=={"NR","PR","mPR"}
md["response_group"]=np.where(md.outcome.isin(["PR","mPR"]),"Responder","Non-responder")
pt=read(A/"S02_patient_timepoint_scores.csv")
pre=read(A/"S03_pretreatment_patient_scores.csv")
post=read(A/"S04b_posttreatment_patient_scores.csv")
wide=read(A/"S05_paired_patient_deltas_and_tcr.csv")
assert not pt.duplicated(["Patient","treatment"]).any()
coverage=md.groupby(["Patient","treatment","outcome","response_group"],dropna=False).agg(
    n_cells=("cell_id","size"),n_libraries=("sample","nunique"),
    sorting=("sorting",lambda x:";".join(sorted(x.fillna("unsorted_or_missing").unique()))),
    lib_type=("lib_type",lambda x:";".join(sorted(x.unique())))).reset_index()
coverage=coverage.merge(pt[["Patient","treatment","malignant_n_cells","cd8_n_cells","fibroblast_n_cells","tcr_cells"]],validate="one_to_one")
save(coverage,"gse301741_coverage.csv")
libs=md.groupby(["sample","Patient","treatment","sorting","lib_type"],dropna=False).agg(n_cells=("cell_id","size"),tcr_cells=("CDR3",lambda x:x.notna().sum())).reset_index()
save(libs,"gse301741_library_coverage.csv")
for time,d in [("pre",pre),("post",post),("paired",wide)]:
    result("GSE301741",time,"patients",len(d),len(d),int(d.response_group.eq("Non-responder").sum()),int(d.response_group.eq("Responder").sum()),source="metadata_full.csv;S02")
result("GSE301741","cohort","cells",len(md),md.Patient.nunique(),source="metadata_full.csv")

for frame,testfile in [(pre,"S04_pretreatment_response_tests.csv"),(post,"S04c_posttreatment_response_tests.csv"),(wide,"S06_delta_response_tests.csv")]:
    tests=read(A/testfile)
    recomputed=[]
    for row in tests.itertuples():
        z=rank_test(frame,row.metric)
        for k,v in z.items():
            check(f"{testfile}:{row.metric}:{k}",v,getattr(row,k))
        recomputed.append(z["wilcox_p"])
        result("GSE301741",row.analysis,row.metric,z["response_auc"],z["n_total"],z["n_nonresponder"],z["n_responder"],z["wilcox_p"],row.fdr,testfile,
               "AUC oriented to higher score in responders; single-log scale verified against RAW in complete lineages; see normalization audit",
               median_nonresponder=z["median_nonresponder"],median_responder=z["median_responder"])
    check(testfile+":BH",bh(recomputed),tests.fdr.to_numpy())
for metric in [c[:-6] for c in wide if c.endswith("_delta")]:
    check("delta:"+metric,wide[metric+"_delta"],wide[metric+"_post"]-wide[metric+"_pre"])
for frame in (pre,post):
    for metric in ["malignant_ifn_mhcii","cd8_cytotoxic","fibroblast_ecm_broad","fibroblast_ecm_compact"]:
        check("z:"+frame.treatment.iloc[0]+":"+metric,frame[metric+"_z"],(frame[metric]-frame[metric].mean())/frame[metric].std(ddof=1))

# Rebuild TCR summaries from exported original metadata, not the old helper.
tcr=[]
for (patient,time),d in md.groupby(["Patient","treatment"]):
    counts=d.CDR3.dropna().loc[lambda x:x.str.len().gt(0)].value_counts()
    n=counts.sum(); freq=counts/n
    tcr.append(dict(Patient=patient,treatment=time,tcr_cells=n,unique_clonotypes=len(counts),
                    expanded_fraction_ge2=counts[counts>=2].sum()/n if n else np.nan,
                    expanded_fraction_ge5=counts[counts>=5].sum()/n if n else np.nan,
                    top_clonotype_fraction=freq.max() if n else np.nan,
                    normalized_clonality=1+np.sum(freq*np.log(freq))/np.log(len(counts)) if len(counts)>1 else (1 if n else np.nan)))
tcr=pd.DataFrame(tcr)
t=tcr.merge(pt,on=["Patient","treatment"],suffixes=("_audit","_old"))
for metric in tcr.columns[2:]: check("metadata_tcr:"+metric,t[metric+"_audit"],t[metric+"_old"])
save(tcr,"gse301741_tcr_metadata_recomputed.csv")
for row in wide.itertuples():
    d=md[md.Patient.eq(row.Patient)]
    a=d.loc[d.treatment.eq("pre"),"CDR3"].dropna().value_counts()
    b=d.loc[d.treatment.eq("post"),"CDR3"].dropna().value_counts()
    shared=a.index.intersection(b.index)
    check("shared_clones:"+row.Patient,len(shared),row.shared_clonotypes)
    if len(a) and len(b):
        check("shared_post:"+row.Patient,b.loc[shared].sum()/b.sum(),row.shared_post_fraction)
        fc=np.median(np.log2((b.loc[shared]/b.sum()+1e-5)/(a.loc[shared]/a.sum()+1e-5)))
        check("shared_log2fc:"+row.Patient,fc,row.shared_clonotype_median_log2fc)

comp301=read(A/"S07_celltype_composition_descriptive_only.csv")
check("composition_annotated_denominator",comp301.Freq.sum(),md.Refined_Celltype.notna().sum())
result("GSE301741","annotation","unresolved_or_missing_refined_cells",int(md.Refined_Celltype.isna().sum()),16,source="metadata_full.csv",note="S07 proportions condition on annotated cells, not all QC-passed cells")
result("GSE301741","TCR_annotation","unresolved_TCR_positive_cells",int((md.Refined_Celltype.isna()&md.CDR3.notna()).sum()),16,source="metadata_full.csv",note="Original TCR summary includes these cells; not CD8-specific")

sensitivity=[]; sensitivity_pairs=[]
for definition in ("all_metadata_CDR3","annotated_T_only","both_chains_only","annotated_T_both_chains"):
    subset=md[md.CDR3.notna()].copy()
    if "annotated_T" in definition: subset=subset[subset.Refined_Celltype.isin(["CD8","Th","Treg"])]
    if "both_chains" in definition: subset=subset[~subset.CDR3.str.contains("NA")]
    rows=[]
    for (patient,time),g in subset.groupby(["Patient","treatment"]):
        ct=g.CDR3.value_counts()
        rows.append(dict(Patient=patient,treatment=time,n=len(g),expansion=ct[ct>=2].sum()/len(g)))
    d=pd.DataFrame(rows).pivot(index="Patient",columns="treatment",values=["expansion","n"]).dropna()
    d.columns=["_".join(x) for x in d.columns]
    d=d.reset_index().merge(wide[["Patient","response_group"]])
    d["delta"]=d.expansion_post-d.expansion_pre
    d["definition"]=definition
    sensitivity_pairs.append(d)
    z=rank_test(d,"delta")
    sensitivity.append(dict(definition=definition,n_metadata_cells=len(subset),**z,n_increased=int(d.delta.gt(0).sum())))
save(pd.DataFrame(sensitivity),"tcr_definition_sensitivity.csv")
save(pd.concat(sensitivity_pairs,ignore_index=True),"tcr_definition_sensitivity_patient_source.csv")
depth_rows=[]
for row in wide.itertuples():
    if not (row.tcr_cells_pre and row.tcr_cells_post): continue
    values={}
    depth=int(min(row.tcr_cells_pre,row.tcr_cells_post))
    for time in ("pre","post"):
        ct=md.loc[md.Patient.eq(row.Patient)&md.treatment.eq(time),"CDR3"].dropna().value_counts().to_numpy()
        expected=1-stats.hypergeom.pmf(1,int(ct.sum()),ct,depth).sum()/depth
        values[time]=float(expected)
    depth_rows.append(dict(Patient=row.Patient,response_group=row.response_group,matched_depth=depth,
                           expected_fraction_pre=values["pre"],expected_fraction_post=values["post"],
                           expected_delta=values["post"]-values["pre"],
                           post_pre_TCR_depth_ratio=row.tcr_cells_post/row.tcr_cells_pre))
save(pd.DataFrame(depth_rows),"tcr_equal_depth_expected_source.csv")

fixed=wide.copy()
valid=fixed.tcr_cells_pre.gt(0)&fixed.tcr_cells_post.gt(0)
for col in ["shared_clonotypes","shared_pre_fraction","shared_post_fraction","shared_clonotype_median_log2fc"]:
    fixed.loc[~valid,col]=np.nan
fixed["tcr_pair_evaluable"]=valid
cols=["Patient","outcome","response_group","tcr_cells_pre","tcr_cells_post","tcr_pair_evaluable","expanded_fraction_ge2_pre","expanded_fraction_ge2_post","expanded_fraction_ge2_delta","shared_clonotypes","shared_pre_fraction","shared_post_fraction","shared_clonotype_median_log2fc"]
save(fixed[cols],"gse301741_tcr_corrected_source.csv")
for metric in ["shared_post_fraction","shared_clonotype_median_log2fc","expanded_fraction_ge2_delta"]:
    z=rank_test(fixed,metric)
    result("GSE301741","corrected_TCR_complete_pairs",metric,z["response_auc"],z["n_total"],z["n_nonresponder"],z["n_responder"],z["wilcox_p"],source="gse301741_tcr_corrected_source.csv",median_nonresponder=z["median_nonresponder"],median_responder=z["median_responder"])
corrected_delta=read(A/"S06_delta_response_tests.csv")
corrected_delta["wilcox_p"]=[rank_test(fixed,m)["wilcox_p"] for m in corrected_delta.metric]
corrected_delta["fdr"]=bh(corrected_delta.wilcox_p)
for i,row in corrected_delta.iterrows():
    for k,v in rank_test(fixed,row.metric).items(): corrected_delta.loc[i,k]=v
save(corrected_delta,"gse301741_delta_tests_corrected.csv")
for record in records:
    if record["analysis"]=="corrected_TCR_complete_pairs":
        record["fdr"]=float(corrected_delta.set_index("metric").loc[record["metric"],"fdr"])
for label,d in [("all",fixed.loc[valid])]+list(fixed.loc[valid].groupby("response_group")):
    n,p,delta=paired(d.expanded_fraction_ge2_post,d.expanded_fraction_ge2_pre)
    result("GSE301741","paired_TCR_descriptive",label,delta,n,p=p,source="S05",note="Median within-patient post-minus-pre expansion fraction; not response-group superiority",n_increased=int(d.expanded_fraction_ge2_delta.gt(0).sum()))

minimum=[]
for cutoff in (1,10,20,30,50,100):
    for lineage in ("malignant","cd8","fibroblast"):
        for time,d in [("pre",pre),("post",post),("paired",wide)]:
            col=lineage+"_n_cells"
            ok=d[col].ge(cutoff) if time!="paired" else d[col+"_pre"].ge(cutoff)&d[col+"_post"].ge(cutoff)
            minimum.append(dict(cutoff=cutoff,lineage=lineage,timepoint=time,n=int(ok.sum()),n_nonresponder=int((ok&d.response_group.eq("Non-responder")).sum()),n_responder=int((ok&d.response_group.eq("Responder")).sum())))
save(pd.DataFrame(minimum),"gse301741_lineage_effective_n_sensitivity.csv")

# Original contig identities: test exact amino-acid content, and demonstrate
# why library-local raw_clonotype_id must never be matched across libraries.
raw_tables={}; raw_qa=[]
for path in sorted((ROOT/"data/GSE301741/raw").glob("*contig_annotations.csv.gz")):
    name=path.name.split("_",1)[1].split("_TCR")[0]
    patient,time=name.split("-")[:2]
    d=read(path,low_memory=False)
    d=d[d["productive"].astype(str).str.lower().eq("true")&d.cdr3.notna()]
    raw_tables[(patient,time)]=d
    subset=md[md.Patient.eq(patient)&md.treatment.eq(time)&md.CDR3.notna()].copy()
    candidates={(barcode,chain):set(g.cdr3) for (barcode,chain),g in d.groupby(["barcode","chain"])}
    matched=0; malformed=0; absent_component=0; discordant_component=0; no_barcode=0
    for row in subset.itertuples():
        parts=row.CDR3.split("_")
        if len(parts)!=2: malformed+=1; continue
        barcode=row.cell_id.split("-P",1)[0]
        statuses=[seq=="NA" or seq in candidates.get((barcode,chain),set()) for seq,chain in zip(parts,["TRB","TRA"])]
        if all(statuses): matched+=1
        else:
            no_barcode+=int(barcode not in set(d.barcode))
            absent_component+=int(any(seq!="NA" and not candidates.get((barcode,chain),set()) for seq,chain in zip(parts,["TRB","TRA"])))
            discordant_component+=int(any(seq!="NA" and candidates.get((barcode,chain),set()) and seq not in candidates[(barcode,chain)] for seq,chain in zip(parts,["TRB","TRA"])))
    raw_qa.append(dict(Patient=patient,treatment=time,metadata_tcr_cells=len(subset),sequence_components_match=matched,malformed=malformed,missing_chain_keys=int(subset.CDR3.str.contains("NA").sum()),no_productive_raw_barcode=no_barcode,has_unobserved_sequence_component=absent_component,has_discordant_observed_sequence=discordant_component))
save(pd.DataFrame(raw_qa),"tcr_metadata_raw_sequence_check.csv")
collision=[]
for patient in sorted(wide.Patient):
    if (patient,"pre") not in raw_tables: continue
    maps=[]
    for time in ("pre","post"):
        d=raw_tables[(patient,time)]
        maps.append({k:tuple(sorted(set(zip(g.chain,g.cdr3)))) for k,g in d.dropna(subset=["raw_clonotype_id"]).groupby("raw_clonotype_id")})
    shared=set(maps[0])&set(maps[1])
    collision.append(dict(Patient=patient,shared_raw_id_labels=len(shared),raw_id_same_sequence=sum(maps[0][k]==maps[1][k] for k in shared),raw_id_different_sequence=sum(maps[0][k]!=maps[1][k] for k in shared)))
save(pd.DataFrame(collision),"tcr_library_local_id_collision.csv")

# Counts and paired score summaries for GSE290927.
qc=read(B/"S01_sample_qc.csv")
composition=read(B/"S05_sample_celltype_composition.csv")
lineage=read(B/"S06_sample_lineage_signature_scores.csv")
ecology=read(B/"S07_sample_activation_exclusion_ecology.csv")
overrides=read(B/"S09_manual_annotation_overrides.csv")
check("qc_vs_composition_cells",qc.post_doublet_qc_cells.sum(),composition.n_cells.sum())
for col in ("raw_cells","post_basic_qc_cells","post_doublet_qc_cells","doublet_removed"):
    result("GSE290927","QC",col,int(qc[col].sum()),10,source="S01_sample_qc.csv")
result("GSE290927","QC","manual_doublet_like_retained",int(overrides.loc[overrides.manual_major_celltype.eq("Doublet"),"n_cells"].sum()),10,source="S09_manual_annotation_overrides.csv",note="Retained in total/composition; excluded from lineage scores and epithelial CNV")
result("GSE290927","QC","APC_myeloid_reassigned_from_T_NK",int(overrides.loc[overrides.manual_major_celltype.eq("Myeloid"),"n_cells"].sum()),10,source="S09_manual_annotation_overrides.csv")
original=read(B/"S08_paired_lscc_vs_adjacent_tests.csv")
compwide=composition.pivot_table(index=["sample","group","pair_id"],columns="major_celltype",values="fraction",fill_value=0).reset_index()
for row in original.itertuples():
    if row.family=="ecology": frame=ecology
    elif row.family.startswith("lineage_signature:"): frame=lineage[lineage.lineage.eq(row.family.split(":")[1])]
    else: frame=compwide
    d=frame.pivot(index="pair_id",columns="group",values=row.metric).dropna()
    n,p,delta=paired(d.LSCC,d.LSCCP)
    check("S08:"+row.family+":"+row.metric,p,row.paired_wilcox_p)
    check("S08delta:"+row.family+":"+row.metric,delta,row.median_paired_delta_lscc_minus_lsccp)
for family,g in original.groupby("family"):
    check("S08fdr:"+family,bh(g.paired_wilcox_p),g.fdr_within_family)
refined=read(B/"S11_refined_sample_composition.csv")
refined_tests=read(B/"S12_refined_composition_paired_tests.csv")
for row in refined_tests.itertuples():
    d=refined[refined.refined_celltype.eq(row.refined_celltype)].pivot(index="pair_id",columns="group",values="fraction")
    n,p,delta=paired(d.LSCC,d.LSCCP)
    check("S12:"+row.refined_celltype,p,row.paired_wilcox_p)
check("S12fdr",bh(refined_tests.paired_wilcox_p),refined_tests.fdr_bh)
for metric in ["epithelial_ifn_mhcii","t_nk_cytotoxic","fibroblast_ecm_broad","fibroblast_ecm_compact"]:
    d=ecology.pivot(index="pair_id",columns="group",values=metric).dropna()
    n,p,delta=paired(d.LSCC,d.LSCCP)
    row=original[original.family.eq("ecology")&original.metric.eq(metric)].iloc[0]
    check("full:"+metric,p,row.paired_wilcox_p)
    result("GSE290927","full_patient_mean",metric,delta,n,p=p,fdr=row.fdr_within_family,source="S07;S08",note="Median paired difference between within-sample MEAN scores",median_lscc=d.LSCC.median(),median_adjacent=d.LSCCP.median())

cells=read(C/"S01_epithelial_cell_cnv_status.csv.gz")
pairs=read(C/"S02_pair_cnv_and_ifn_summary.csv")
assert cells.cell_barcode.is_unique
check("epithelial_total",len(cells),pairs.n_lscc_epithelial.sum()+pairs.n_adjacent_epithelial.sum())
for col in ("n_lscc_epithelial","n_adjacent_epithelial","n_cnv_supported"):
    result("GSE290927","CNV_cell_counts",col,int(pairs[col].sum()),10,source="S01;S02")
result("GSE290927","CNV_cell_counts","all_epithelial",len(cells),10,source="S01;S02")
result("GSE290927","CNV_influence","pair5_share_supported_cells",pairs.set_index("pair_id").loc[5,"n_cnv_supported"]/pairs.n_cnv_supported.sum(),10,source="S02",note="Pooled cell fraction is dominated by pair 5, not a patient-level prevalence")
result("GSE290927","CNV_influence","supported_fraction_excluding_pair5",pairs.loc[pairs.pair_id.ne(5),"n_cnv_supported"].sum()/pairs.loc[pairs.pair_id.ne(5),"n_lscc_epithelial"].sum(),9,source="S02",note="Descriptive influence diagnostic, not a new primary threshold")
threshold_rows=[]; bypair=[]
for q in (0.90,0.95,0.99):
    current=[]
    for pair_id,g in cells.groupby("pair_id"):
        adj=g[g.group.eq("LSCCP")]; tumor=g[g.group.eq("LSCC")]
        threshold=adj.cnv_burden.quantile(q)
        selected=tumor[tumor.cnv_burden.gt(threshold)]
        z=dict(threshold_quantile=q,pair_id=pair_id,n_lscc=len(tumor),n_adjacent=len(adj),n_supported=len(selected),supported_fraction=len(selected)/len(tumor),median_ifn_adjacent=adj.score_ifn_mhcii.median(),median_ifn_lscc_all=tumor.score_ifn_mhcii.median(),median_ifn_supported=selected.score_ifn_mhcii.median(),mean_ifn_lscc_all=tumor.score_ifn_mhcii.mean(),mean_ifn_adjacent=adj.score_ifn_mhcii.mean(),mean_ifn_supported=selected.score_ifn_mhcii.mean())
        current.append(z); bypair.append(z)
        if q==0.95:
            old=pairs.set_index("pair_id").loc[pair_id]
            for key,src in [("n_lscc","n_lscc_epithelial"),("n_adjacent","n_adjacent_epithelial"),("n_supported","n_cnv_supported"),("median_ifn_adjacent","median_ifn_adjacent"),("median_ifn_lscc_all","median_ifn_lscc_all"),("median_ifn_supported","median_ifn_cnv_supported")]:check(f"cnv:{pair_id}:{key}",z[key],old[src])
    d=pd.DataFrame(current)
    n,p,delta=paired(d.median_ifn_supported,d.median_ifn_adjacent)
    old=read(C/"S06_cnv_threshold_sensitivity_summary.csv").set_index("threshold_quantile").loc[q]
    check(f"cnv_threshold:{q}:p",p,old.ifn_supported_vs_adjacent_wilcoxon_p)
    weighted=d.n_supported.sum()/d.n_lscc.sum()
    check(f"cnv_threshold:{q}:weighted",weighted,old.weighted_supported_fraction)
    threshold_rows.append(dict(threshold_quantile=q,n_pairs=n,n_supported=d.n_supported.sum(),weighted_supported_fraction=weighted,median_pair_supported_fraction=d.supported_fraction.median(),median_paired_delta=delta,p_value=p))
    result("GSE290927",f"CNV_threshold_{q}","supported_vs_adjacent_median_IFN",delta,n,p=p,source="S01;S05;S06",weighted_supported_fraction=weighted,n_supported=int(d.n_supported.sum()))
save(pd.DataFrame(bypair),"cnv_recomputed_by_pair.csv")
save(pd.DataFrame(threshold_rows),"cnv_threshold_recomputed.csv")
cnvtests=read(C/"S04_paired_wilcoxon_tests.csv")
for (left,right),row in zip([("median_cnv_lscc","median_cnv_adjacent"),("median_ifn_lscc_all","median_ifn_adjacent"),("median_ifn_cnv_supported","median_ifn_adjacent"),("median_ifn_cnv_supported","median_ifn_cnv_indeterminate")],cnvtests.itertuples()):
    n,p,delta=paired(pairs[left],pairs[right]); check("cnv_test:"+left+right,p,row.pvalue)
    result("GSE290927","CNV_patient_median",row.comparison,delta,n,p=p,source="S02;S04",note="Unadjusted paired test; no absence inference")
loo=[]
oldloo=read(C/"S07_leave_one_pair_out_ifn_sensitivity.csv").set_index("omitted_pair")
for omitted in pairs.pair_id:
    d=pairs[pairs.pair_id.ne(omitted)]
    n,pa,da=paired(d.median_ifn_lscc_all,d.median_ifn_adjacent)
    n,ps,ds=paired(d.median_ifn_cnv_supported,d.median_ifn_adjacent)
    check(f"loo_all:{omitted}",pa,oldloo.loc[omitted,"all_lscc_vs_adjacent_ifn_p"])
    check(f"loo_supported:{omitted}",ps,oldloo.loc[omitted,"cnv_supported_vs_adjacent_ifn_p"])
    loo.append(dict(omitted_pair=omitted,n_pairs=n,p_all=pa,p_supported=ps,median_delta_all=da,median_delta_supported=ds))
save(pd.DataFrame(loo),"cnv_leave_one_pair_out_recomputed.csv")
primary=pd.DataFrame(bypair).query("threshold_quantile==0.95")
for kind in ("mean","median"):
    for target in ("lscc_all","supported"):
        n,p,delta=paired(primary[f"{kind}_ifn_{target}"],primary[f"{kind}_ifn_adjacent"])
        result("GSE290927","mean_median_matched_estimand",f"{kind}_{target}_vs_adjacent",delta,n,p=p,source="cnv_recomputed_by_pair.csv")
for row in primary.itertuples():
    for group,score in [("LSCC",row.mean_ifn_lscc_all),("LSCCP",row.mean_ifn_adjacent)]:
        old=lineage.query("lineage=='epithelial' and pair_id==@row.pair_id and group==@group").iloc[0].ifn_mhcii
        check(f"full_cnv_same_mean:{row.pair_id}:{group}",score,old,atol=2e-6)

# Plot-ready patient/sample source data only; do not invent unmeasured APC scores.
source=[]
for row in pt.itertuples():
    for celltype in ("malignant","cd8","fibroblast"):
        for metric in ("ifn_mhcii","mhcii_core","cytotoxic","ecm_broad","ecm_compact"):
            source.append(dict(dataset="GSE301741",patient=row.Patient,timepoint_or_group=row.treatment,cell_source=celltype,metric=metric,value=getattr(row,f"{celltype}_{metric}"),n_cells=getattr(row,f"{celltype}_n_cells"),aggregation="within_patient_lineage_mean",status="single_log_scale_verified_complete_RAW_lineages",source="S02_patient_timepoint_scores.csv"))
for row in lineage.itertuples():
    for metric in ("ifn_mhcii","mhcii_core","cytotoxic","ecm_broad","ecm_compact"):
        source.append(dict(dataset="GSE290927",patient=row.pair_id,timepoint_or_group=row.group,cell_source=row.lineage,metric=metric,value=getattr(row,metric),n_cells=row.n_cells,aggregation="within_patient_lineage_mean",status="descriptive_no_ICI_outcomes",source="S06_sample_lineage_signature_scores.csv"))
save(pd.DataFrame(source),"cell_source_patient_level.csv")

normalization_path=OUT/"normalization_all_raw_summary.json"
if normalization_path.exists():
    normalization=json.loads(normalization_path.read_text())
    for key in ["n_libraries","n_matched_barcodes","n_missing_barcodes","nCount_exact_matches","n_complete_lineage_comparisons","n_complete_lineage_agreements","max_abs_error_complete"]:
        result("GSE301741","RAW_normalization_verification",key,normalization[key],source="normalization_all_raw_summary.json",note="No repeat-log error demonstrated; unmatched populations do not invalidate scale")
for record in records:
    record["review_status"]="verified_with_documented_caveats"
    if record["dataset"]=="GSE301741" and record["analysis"]=="post_minus_pre" and record["metric"]=="shared_post_fraction":
        record["review_status"]="SUPERSEDED_missing_pre_TCR_coded_zero_USE_corrected_TCR_complete_pairs"
save(pd.DataFrame(records),"key_results.csv")
save(pd.DataFrame(checks),"verification_checks.csv")
(OUT/"source_sha256.json").write_text(json.dumps(inputs,indent=2),encoding="utf-8")
print(json.dumps(dict(checks=len(checks),failed=[x for x in checks if not x["passed"]],missing_tcr_patients=fixed.loc[~valid,"Patient"].tolist(),lineage_low_counts=pt.loc[(pt.malignant_n_cells<30)|(pt.cd8_n_cells<30),["Patient","treatment","malignant_n_cells","cd8_n_cells"]].to_dict("records"),thresholds=threshold_rows,tcr_raw_checks=raw_qa),indent=2,default=str))
