"""Predefined, low-dimensional sensitivity analyses. No patient-level shared outputs."""
from pathlib import Path
import csv,gzip,sys
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
D=Path(__file__).resolve().parents[1]; R=D.parents[1]; O=D/'analysis';O.mkdir(exist_ok=True)
V=R/'results/project_review_v5/spatial'; B=R/'results/project_review_v4/bulk'
sys.path.insert(0,str(V))
from firth_core import fit,profile
def model(X,y):
    z=np.column_stack([np.ones(len(y)),X]);m=fit(z,y);v=profile(z,y,m,1)
    return dict(OR=np.exp(m['beta'][1]),lower=np.exp(v['beta_ci_low']),upper=np.exp(v['beta_ci_high']),p=v['profile_p'])
def clinical():
    d=pd.read_csv(B/'GSE159067_patient_scores.csv'); assert d.geo_accession.is_unique
    with gzip.open(R/'data/GSE159067_series_matrix.txt.gz','rt') as f:
        for row in csv.reader(f,delimiter='\t'):
            if not row:continue
            if row[0]=='!Sample_geo_accession':ids=row[1:]
            if row[0]=='!Sample_characteristics_ch1' and row[1].startswith('tobacco status:'):tob=[int(k.split(': ')[1]) for k in row[1:]]
    d=d.merge(pd.DataFrame({'geo_accession':ids,'tobacco_code':tob}),validate='1:1')
    assert len(d)==102 and d.ORR.sum()==11
    d['oropharynx']=(d.site=='Oropharynx').astype(int)
    assert np.all(d['late_line']==(d['immunotherapy line']>1))
    mods=['AP','Cytotoxic','ECM','Activation_minus_ECM']
    d[mods].corr(method='spearman').rename_axis('module').to_csv(O/'main_correlations.csv')
    groups=[]
    for c in ['immunotherapy line','site','HPV','Sex','tobacco_code']:
        for k,g in d.groupby(c,dropna=False):
            for m in mods:groups.append(dict(variable=c,level='unknown' if pd.isna(k) else k,n=len(g),responses=int(g.ORR.sum()),module=m,median=g[m].median(),Q1=g[m].quantile(.25),Q3=g[m].quantile(.75)))
    pd.DataFrame(groups).to_csv(O/'clinical_strata.csv',index=False)
    out=[]
    for m in ['AP','Cytotoxic']:
        for adj in [None,'late_line','oropharynx','HPV','tobacco_code','PTPRC','age','Sex']:
            g=d.dropna(subset=[m]+([adj] if adj else [])); z=((g[m]-d[m].mean())/d[m].std(ddof=1)).to_numpy()[:,None]
            if adj:
                a=g[adj] if adj!='Sex' else (g.Sex=='M').astype(int)
                z=np.column_stack([z,(a-a.mean())/a.std(ddof=1)])
            out.append(dict(module=m,covariate=adj or 'none',n=len(g),events=g.ORR.sum(),**model(z,g.ORR.to_numpy())))
    t=pd.DataFrame(out);t.to_csv(O/'main_adjusted_OR.csv',index=False);print(t.round(3).to_string(index=False))
def spatial(d,idx):
    x=np.stack([d[[k+'_'+a+'_expression' for k in ['CD8','GZMA','GZMB']]].to_numpy() for a in ['Tumour','TME']],axis=1)
    stats=x[idx].reshape(-1,3)
    t=((x-stats.mean(0))/stats.std(0,ddof=1)).mean(axis=2)
    return np.column_stack([t.mean(1),t[:,0]-t[:,1]])
def cv(d,endpoint,name,make):
    y=d[endpoint].to_numpy();n=len(y);allidx=np.arange(n)
    def pred(idx,ev):
        x=make(idx); z=(x-x[idx].mean(0))/x[idx].std(0,ddof=1)
        z=np.column_stack([np.ones(n),z]); b=fit(z[idx],y[idx])['beta']
        return expit(z[ev]@b)
    apparent=pred(allidx,allidx); hold=np.array([pred(allidx[allidx!=i],[i])[0] for i in allidx])
    v=np.column_stack([np.ones(n),logit(hold)])
    b=minimize(lambda b:np.sum(np.logaddexp(0,v@b)-y*(v@b)),[0.,1.],jac=lambda b:v.T@(expit(v@b)-y),method='BFGS',tol=1e-9).x
    return dict(model=name,endpoint=endpoint,n=n,events=sum(y),observed=y.mean(),mean_LOO_probability=hold.mean(),apparent_AUC=roc_auc_score(y,apparent),LOO_AUC=roc_auc_score(y,hold),apparent_Brier=np.mean((apparent-y)**2),LOO_Brier=np.mean((hold-y)**2),LOO_null_Brier=np.mean(((y.sum()-y)/(n-1)-y)**2),LOO_cal_intercept=b[0],LOO_cal_slope=b[1])
def run():
    clinical();d=pd.read_csv(V/'patient_source.csv');assert d.patient.is_unique and len(d)==33
    assert np.allclose(spatial(d,np.arange(33)),d[['cyto_mean','cyto_contrast']].to_numpy())
    r=[cv(d,e,'Mean + contrast',lambda idx:spatial(d,idx)) for e in ['ORR','DCR']]
    hra=pd.read_csv(B/'HRA015910_patient_scores.csv');assert len(hra)==60 and hra.sample_id.is_unique and hra.R.sum()==17
    for cols in [['CPS'],['CPS','AP']]:
        r.append(cv(hra,'R',' + '.join(cols),lambda idx:hra[cols].to_numpy()))
    t=pd.DataFrame(r);print(t.round(3).to_string(index=False));t.to_csv(O/'model_diagnostics.csv',index=False)
    s=pd.read_csv(V/'results_firth.csv').query("model=='primary_mean_plus_contrast'")
    s.to_csv(O/'spatial_inference.csv',index=False)
    pd.read_csv(V/'results_lopo_firth_ranges.csv').to_csv(O/'spatial_influence.csv',index=False)
    cov=R/'results/project_review_v4/tables/S2_score_coverage'
    rows=[]
    def add(d,name,keys):
        for _,a in d.iterrows():rows.append([name]+[a[k] for k in keys])
    for file,name in [('GSE159067_gene_coverage','Advanced ICI'),('HRA015910_gene_coverage','Neoadjuvant hypopharynx')]:
        add(pd.read_csv(cov/(file+'.csv')),name,['module','requested','available','present'])
    add(pd.read_csv(cov/'gene_set_coverage.csv'),'General clinical',['signature','requested_n','measured_n','genes'])
    add(pd.read_csv(cov/'S01_signature_gene_coverage.csv'),'Perioperative single-cell',['signature','n_defined','n_present','present_genes'])
    add(pd.read_csv(cov/'S03_marker_and_signature_coverage.csv'),'Paired larynx single-cell',['program','n_defined','n_present','present_genes'])
    for label,genes in [('AP/checkpoint','HLA-DR;B2M;PD-L1'),('Cytotoxic','CD8;GZMA;GZMB'),('Stromal','Fibronectin;SMA;FAP-alpha')]:rows.append(['Spatial protein',label,3,3,genes])
    pd.DataFrame(rows,columns=['cohort','readout','nominal','measured','members_source_list']).to_csv(O/'assay_coverage.csv',index=False)
if __name__=='__main__':run()

