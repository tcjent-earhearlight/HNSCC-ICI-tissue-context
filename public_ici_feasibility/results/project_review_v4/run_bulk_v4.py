"""Reproducible V4 audit; all writes stay in this new review directory."""
from pathlib import Path
import ast
import gzip
import hashlib
import json
import platform
import re
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
BULK = OUT / 'bulk'
FIG = OUT / 'figures'
for d in [BULK, FIG / 'Figure1', FIG / 'Figure6', FIG / 'Supplementary']:
    d.mkdir(parents=True, exist_ok=True)
AUTHOR = Path('/path/to/authorized_hypopharyngeal')
SEED = 20261007
NBOOT = 5000
NPERM = 10000
GENES = {
    'AP': ['STAT1','IRF1','IFNG','CXCL9','CXCL10','CD74','HLA-DRA','HLA-DRB1','HLA-DPA1','HLA-DPB1','HLA-DQA1','HLA-DQB1','CIITA'],
    'Cytotoxic': ['CD8A','CD8B','GZMA','GZMB','PRF1','NKG7','CCL5','CXCL9','CXCL10','IFNG'],
    'ECM': ['COL1A1','COL1A2','COL3A1','COL5A1','FN1','MMP1','MMP2','MMP9','SPP1','ITGB1','COL17A1','GPNMB','TTN'],
    'Compact_resistance': ['COL17A1','MMP1','TTN','GPNMB'],
    'MHCII_core': ['CD74','HLA-DRA','HLA-DRB1','HLA-DPA1','HLA-DPB1','HLA-DQA1','HLA-DQB1','CIITA'],
    'AP_no_shared': ['STAT1','IRF1','CD74','HLA-DRA','HLA-DRB1','HLA-DPA1','HLA-DPB1','HLA-DQA1','HLA-DQB1','CIITA'],
    'Cytotoxic_no_shared': ['CD8A','CD8B','GZMA','GZMB','PRF1','NKG7','CCL5'],
    'HRA_legacy_cytotoxic': ['CD8A','CD8B','GZMA','GZMB','PRF1','NKG7','GNLY','IFNG'],
    'CAF_structural': ['COL1A1','COL1A2','COL3A1','FN1','POSTN','ACTA2','TAGLN','DCN','LUM'],
    'Chemokine_context': ['CCL3','CCL4','CXCL2','CXCL8','IL1B'],
    'Neutrophil_context': ['FCGR3B','CSF3R','CXCR2','S100A8','S100A9','MPO','ELANE','FUT4'],
    'Checkpoint': ['PDCD1','CD274','PDCD1LG2','CTLA4','LAG3','TIGIT','HAVCR2','IDO1'],
}
PRIMARY = ['AP','Cytotoxic','ECM','Activation_minus_ECM']
LABELS = {'AP':'IFN / AP-associated','Cytotoxic':'Cytotoxic / inflamed','ECM':'Broad remodeling','Activation_minus_ECM':'Activation - ECM','CPS':'PD-L1 CPS'}
COLORS = {'AP':'#2F6F9F','Cytotoxic':'#6F8F4E','ECM':'#D98C30','Activation_minus_ECM':'#B95C70','CPS':'#6F7782'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'savefig.facecolor':'white','axes.labelcolor':'#24313F','text.color':'#24313F'})
PANEL_ROWS = []
MANIFEST = []

def record_input(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    MANIFEST.append({'path':str(p),'bytes':p.stat().st_size,'sha256':h.hexdigest()})

def zcols(d):
    return (d-d.mean())/d.std(ddof=0).replace(0,np.nan)

def read_geo(p):
    rows={}
    with gzip.open(p,'rt') as f:
        for line in f:
            if line.startswith('!series_matrix_table_begin'): break
            if not line.startswith('!Sample_'): continue
            a=[s.strip().strip('"') for s in line.rstrip('\n').split('\t')]
            if a[0]=='!Sample_characteristics_ch1':
                fields=[s.split(':',1) for s in a[1:]]
                if all(len(x)==2 for x in fields) and len({x[0] for x in fields})==1:
                    rows[fields[0][0].strip()]=[x[1].strip() for x in fields]
            elif a[0][8:] not in rows: rows[a[0][8:]]=a[1:]
    return pd.DataFrame(rows).set_index('description')

def scores(logexpr, name):
    logexpr.index=logexpr.index.str.upper()
    logexpr=logexpr.groupby(level=0).mean()
    z=zcols(logexpr.T).T
    cov=[]; res={}
    for k,genes in GENES.items():
        present=[g for g in genes if g in z.index and z.loc[g].notna().any()]
        res[k]=z.loc[present].mean(axis=0) if present else pd.Series(np.nan,index=z.columns)
        cov.append({'dataset':name,'module':k,'requested':len(genes),'available':len(present),'genes':';'.join(genes),'present':';'.join(present),'missing':';'.join(g for g in genes if g not in present)})
    s=pd.DataFrame(res)
    zz=zcols(s)
    s['Activation']=(zz.AP+zz.Cytotoxic)/2
    s['Activation_minus_ECM']=(zz.AP+zz.Cytotoxic-zz.ECM)/3
    s['Activation_minus_compact']=(zz.AP+zz.Cytotoxic-zz.Compact_resistance)/3
    s['Legacy_HRA_composite']=s.AP+s.HRA_legacy_cytotoxic-s.CAF_structural
    if 'PTPRC' in z.index: s['PTPRC']=z.loc['PTPRC']
    pd.DataFrame(cov).to_csv(BULK/f'{name}_gene_coverage.csv',index=False)
    return s

def auc_samples(y, x, seed=SEED):
    p=x[y==1]; n=x[y==0]
    w=(p[:,None]>n[None,:]).astype(float)+.5*(p[:,None]==n[None,:])
    rng=np.random.default_rng(seed)
    wp=rng.multinomial(len(p),np.ones(len(p))/len(p),size=NBOOT)/len(p)
    wn=rng.multinomial(len(n),np.ones(len(n))/len(n),size=NBOOT)/len(n)
    return np.einsum('bi,ij,bj->b',wp,w,wn,optimize=True)

def auc_perm(y,x):
    r=stats.rankdata(x); np_=int(y.sum()); nn=len(y)-np_
    rng=np.random.default_rng(SEED)
    idx=np.argpartition(rng.random((NPERM,len(y))),np_-1,axis=1)[:,:np_]
    null=(r[idx].sum(axis=1)-np_*(np_+1)/2)/(np_*nn)
    obs=roc_auc_score(y,x)
    return (1+sum(abs(null-.5)>=abs(obs-.5)-1e-12))/(NPERM+1)

def evaluate(df, endpoint, names, dataset):
    rows=[]
    for k in names:
        d=df[[endpoint,k]].dropna(); y=d[endpoint].to_numpy(int); x=d[k].to_numpy(float)
        if len(np.unique(y))<2: continue
        a=roc_auc_score(y,x); ci=np.quantile(auc_samples(y,x),[.025,.975]); p=auc_perm(y,x)
        u=stats.mannwhitneyu(x[y==1],x[y==0],alternative='two-sided',method='asymptotic').pvalue
        rows.append({'dataset':dataset,'endpoint':endpoint,'module':k,'n':len(d),'n_positive':int(y.sum()),'n_negative':int((y==0).sum()),'auc':a,'ci_low':ci[0],'ci_high':ci[1],'permutation_p':p,'mw_p':u,'median_positive':np.median(x[y==1]),'median_negative':np.median(x[y==0])})
    t=pd.DataFrame(rows)
    t['fdr_all_tested']=multipletests(t.permutation_p,method='fdr_bh')[1]
    t['fdr_primary']=np.nan
    mask=t.module.isin(PRIMARY)
    if mask.any(): t.loc[mask,'fdr_primary']=multipletests(t.loc[mask,'permutation_p'],method='fdr_bh')[1]
    return t

def auc_delta(df,endpoint,a,b,dataset):
    d=df[[endpoint,a,b]].dropna(); y=d[endpoint].to_numpy(int)
    aa=roc_auc_score(y,d[a]); bb=roc_auc_score(y,d[b]); delta=auc_samples(y,d[b].to_numpy())-auc_samples(y,d[a].to_numpy())
    ci=np.quantile(delta,[.025,.975])
    return {'dataset':dataset,'endpoint':endpoint,'reference':a,'comparison':b,'n':len(d),'auc_reference':aa,'auc_comparison':bb,'delta':bb-aa,'ci_low':ci[0],'ci_high':ci[1],'bootstrap_fraction_delta_le_zero':np.mean(delta<=0)}

def correlations(df,dataset):
    rows=[]
    for a,b in [('AP','Cytotoxic'),('AP_no_shared','Cytotoxic_no_shared')]:
        d=df[[a,b,'PTPRC']].dropna(); r=d.rank(); x=np.column_stack([np.ones(len(d)),r.PTPRC])
        rx=r[a]-x@np.linalg.lstsq(x,r[a],rcond=None)[0]
        ry=r[b]-x@np.linalg.lstsq(x,r[b],rcond=None)[0]
        rows.append({'dataset':dataset,'a':a,'b':b,'n':len(d),'spearman':stats.spearmanr(d[a],d[b]).statistic,'partial_spearman_PTPRC':stats.pearsonr(rx,ry).statistic})
    return rows

def savefig(fig,folder,stem,role,source):
    p=FIG/folder/stem
    fig.savefig(str(p)+'.png',dpi=300,bbox_inches='tight')
    fig.savefig(str(p)+'.pdf',bbox_inches='tight')
    plt.close(fig)
    PANEL_ROWS.append({'panel':stem,'png':str(p)+'.png','pdf':str(p)+'.pdf','role':role,'source':source})

def boxplot_panel(df,endpoint,ts,names,folder,stem,title):
    fig,axes=plt.subplots(1,len(names),figsize=(3.0*len(names),3.1),layout='constrained')
    axes=np.atleast_1d(axes)
    for ax,k in zip(axes,names):
        d=df[[endpoint,k]].dropna(); vals=[d.loc[d[endpoint]==i,k].values for i in [0,1]]
        b=ax.boxplot(vals,positions=[0,1],patch_artist=True,showfliers=False,widths=.5)
        rng=np.random.default_rng(SEED)
        for i,color in enumerate(['#B95C70','#2F6F9F']):
            b['boxes'][i].set(facecolor=color,alpha=.22)
            ax.scatter(rng.normal(i,.055,len(vals[i])),vals[i],s=12,c=color,edgecolors='white',linewidth=.3,zorder=3)
        t=ts.loc[(ts.endpoint==endpoint)&(ts.module==k)].iloc[0]
        ax.set_title(f'{LABELS.get(k,k)}\nAUC {t.auc:.3f} [{t.ci_low:.3f}, {t.ci_high:.3f}]',fontsize=9)
        labs={'ORR':['Non-ORR','ORR'],'HOT':['COLD','HOT'],'R':['NR','R']}[endpoint]
        ax.set_xticks([0,1],[f'{x}\nn={len(v)}' for x,v in zip(labs,vals)])
        ax.set_ylabel('Module score'); ax.grid(axis='y',alpha=.15)
    fig.suptitle(title,fontsize=11)
    savefig(fig,folder,stem,title,f'bulk/{"GSE159067" if folder=="Figure1" else "HRA015910"}_patient_scores.csv')

def roc_panel(df,endpoint,ts,names,folder,stem,title):
    fig,ax=plt.subplots(figsize=(4.7,4),layout='constrained')
    for k in names:
        d=df[[endpoint,k]].dropna(); f,t,_=roc_curve(d[endpoint],d[k]); rr=ts.loc[(ts.endpoint==endpoint)&(ts.module==k)].iloc[0]
        ax.plot(f,t,label=f'{LABELS.get(k,k)}: {rr.auc:.3f}',color=COLORS.get(k,'#696969'),lw=1.5)
    ax.plot([0,1],[0,1],ls='--',c='#888888',lw=.8)
    ax.set(xlabel='False-positive rate',ylabel='True-positive rate',xlim=(0,1),ylim=(0,1.02),title=title)
    ax.legend(loc='lower right',fontsize=8,frameon=False)
    savefig(fig,folder,stem,title,'bulk/response_tests.csv')

def main():
    inp=ROOT/'data/GSE159067_IHN_log2cpm_data.txt.gz'; meta=ROOT/'data/GSE159067_series_matrix.txt.gz'
    for p in [inp,meta]: record_input(p)
    e=pd.read_csv(inp,sep='\t',index_col=0); m=read_geo(meta); e=e.loc[:,m.index]
    assert m.index.is_unique and e.columns.is_unique
    s=scores(e,'GSE159067'); d=m.join(s)
    d['ORR']=d['best response on immunotherapy (recist)'].map({'CR':1,'PR':1,'SD':0,'PD':0})
    d['HOT']=d['hot score'].map({'HOT':1,'COLD':0})
    d['DCR']=d['best response on immunotherapy (recist)'].map({'CR':1,'PR':1,'SD':1,'PD':0})
    for c in ['age','immunotherapy line','os (month)','os (event)','pfs (month)','pfs (event)','hpv status (0 or 1 or 2 if unknown)']:
        d[c]=pd.to_numeric(d[c],errors='coerce')
    d['HPV']=d['hpv status (0 or 1 or 2 if unknown)'].replace(2,np.nan)
    d['late_line']=(d['immunotherapy line']>=2).astype(int)
    cols=['geo_accession','site','age','Sex','immunotherapy line','HPV','late_line','best response on immunotherapy (recist)','ORR','HOT','DCR','os (month)','os (event)','pfs (month)','pfs (event)']+list(s.columns)
    d[cols].to_csv(BULK/'GSE159067_patient_scores.csv',index=False)
    old=pd.read_csv(ROOT/'figure_source_tables/gse159067_sample_scores_with_clinical.csv',index_col=0)
    reconc=[]
    for new,oldname in [('AP','ifn_mhc_ii_antigen_presentation'),('Cytotoxic','t_cell_cytotoxic_inflamed'),('ECM','ecm_fibroblast_remodeling'),('Activation_minus_ECM','fusion_activation_minus_ecm'),('Activation_minus_compact','fusion_activation_minus_cd45_ecm_core')]:
        diff=(d[new]-old.loc[d.index,oldname]).abs().max()
        reconc.append({'dataset':'GSE159067','module':new,'max_abs_diff':diff,'agrees':bool(diff<1e-9)})
        assert diff<1e-9, (new,diff)
    names=PRIMARY+['Activation','Activation_minus_compact','MHCII_core','AP_no_shared','Cytotoxic_no_shared']
    tests=[evaluate(d,k,names,'GSE159067') for k in ['ORR','HOT','DCR']]
    deltas=[auc_delta(d,'ORR','AP',k,'GSE159067') for k in ['Cytotoxic','Activation','Activation_minus_ECM','Activation_minus_compact']]
    cr=correlations(d,'GSE159067')
    excluded=d.loc[~d.site.isin(['Oral cavity','Oropharynx','Hypopharynx','Larynx'])]
    mucosal=d.drop(index=excluded.index)
    st=evaluate(mucosal,'ORR',PRIMARY,'GSE159067_four_canonical_sites')
    st.to_csv(BULK/'GSE159067_site_sensitivity.csv',index=False)
    rawfile=AUTHOR/'60例_processed_bulk_RNAseq_matrix_R17.csv'; clinfile=AUTHOR/'60例_clinical_response_table_R17.xlsx'
    for p in [rawfile,clinfile]: record_input(p)
    cl=pd.read_excel(clinfile,sheet_name='Clinical_response').set_index('Expression_Sample_ID')
    raw=pd.read_csv(rawfile).set_index('GeneUID'); assert set(raw.columns)==set(cl.index)
    gtf=ROOT/'data/references/gencode.v44.basic.annotation.gtf.gz'; gene_map={}
    with gzip.open(gtf,'rt') as f:
        for line in f:
            if line.startswith('#'): continue
            a=line.split('\t')
            if len(a)>8 and a[2]=='gene':
                gid=re.search(r'gene_id "([^"]+)"',a[8]); gn=re.search(r'gene_name "([^"]+)"',a[8])
                if gid and gn: gene_map[gid[1].split('.')[0]]=gn[1]
    raw.index=raw.index.str.split('.').str[0].map(gene_map)
    mapped=raw.loc[raw.index.notna()].groupby(level=0).median()
    hs=scores(np.log2(mapped+1),'HRA015910'); h=cl.join(hs); h['R']=h.Response.map({'R':1,'NR':0}); h['CPS']=pd.to_numeric(h.CPS_Score,errors='coerce')
    hz=zcols(np.log2(mapped+1).T).T
    shared_rows=[]
    for k in ['AP','Cytotoxic','ECM']:
        shared=[g for g in GENES[k] if g in e.index and g in hz.index]
        h[k+'_GSE_panel']=hz.loc[shared].mean(axis=0)
        shared_rows.append({'module':k,'n':len(shared),'genes':';'.join(shared)})
    commonz=zcols(h[['AP_GSE_panel','Cytotoxic_GSE_panel','ECM_GSE_panel']])
    h['Composite_GSE_panel']=(commonz.AP_GSE_panel+commonz.Cytotoxic_GSE_panel-commonz.ECM_GSE_panel)/3
    pd.DataFrame(shared_rows).to_csv(BULK/'cross_platform_shared_genes.csv',index=False)
    evaluate(h,'R',['AP_GSE_panel','Cytotoxic_GSE_panel','ECM_GSE_panel','Composite_GSE_panel'],'HRA015910_GSE_observable_intersection').to_csv(BULK/'HRA015910_shared_gene_sensitivity.csv',index=False)
    assert len(h)==60 and h.R.notna().all()
    hs2=h.copy(); hs2.insert(0,'sample_id',[f'HRA{i+1:03}' for i in range(len(h))])
    hs2.drop(columns=['R17_ID','Cohort_ID','Clinical_ID','Clinical_Sample_ID'],errors='ignore').to_csv(BULK/'HRA015910_patient_scores.csv',index=False)
    oldh=pd.read_csv(ROOT/'results/hra015910_hpscc_validation/HRA015910_clinical_scores.csv').set_index('Expression_Sample_ID')
    for new,oldname in [('AP','AP_IFN_MHCII'),('HRA_legacy_cytotoxic','Tcell_cytotoxic'),('CAF_structural','ECM_stromal'),('Legacy_HRA_composite','Activation_minus_ECM')]:
        diff=(h[new]-oldh.loc[h.index,oldname]).abs().max()
        reconc.append({'dataset':'HRA015910_legacy','module':new,'max_abs_diff':diff,'agrees':bool(diff<1e-9)})
        assert diff<1e-9,(new,diff)
    hnames=names+['CPS','HRA_legacy_cytotoxic','CAF_structural','Legacy_HRA_composite','Chemokine_context','Neutrophil_context','Checkpoint']
    ht=evaluate(h,'R',hnames,'HRA015910'); tests.append(ht)
    deltas += [auc_delta(h,'R','AP',k,'HRA015910') for k in ['Cytotoxic','Activation','Activation_minus_ECM']]
    deltas += [auc_delta(h,'R','CPS',k,'HRA015910') for k in ['AP','Cytotoxic','Activation_minus_ECM']]
    cr+=correlations(h,'HRA015910')
    cps=[]
    for cutoff in [1,5,10,20]:
        tab=pd.crosstab(h.CPS>=cutoff,h.R).reindex(index=[False,True],columns=[0,1],fill_value=0)
        odds,p=stats.fisher_exact(tab.values)
        cps.append({'cutoff':cutoff,'n_low':int(tab.loc[False].sum()),'R_low':int(tab.loc[False,1]),'n_high':int(tab.loc[True].sum()),'R_high':int(tab.loc[True,1]),'fisher_p':p,'odds_ratio':odds})
    pd.DataFrame(cps).to_csv(BULK/'HRA015910_CPS_cutoffs.csv',index=False)
    pd.DataFrame(reconc).to_csv(BULK/'historical_reconciliation.csv',index=False)
    pd.DataFrame(deltas).to_csv(BULK/'paired_auc_increments.csv',index=False)
    pd.DataFrame(cr).to_csv(BULK/'shared_gene_PTPRC_sensitivity.csv',index=False)
    alltests=pd.concat(tests,ignore_index=True); alltests.to_csv(BULK/'response_tests.csv',index=False)
    t=alltests.loc[alltests.dataset=='GSE159067']
    fig,ax=plt.subplots(figsize=(4.3,3.0),layout='constrained'); v=d['best response on immunotherapy (recist)'].value_counts().reindex(['PD','SD','PR','CR'])
    bars=ax.bar(v.index,v.values,color=['#B95C70','#D98C30','#86ADC7','#2F6F9F']); ax.bar_label(bars,padding=3)
    ax.set(ylabel='Patients',ylim=(0,75),title='Pretreatment ICI cohort (n=102)'); ax.text(.98,.93,'ORR 11 / 102\nOS events 92\nPFS events 96',transform=ax.transAxes,ha='right',va='top',fontsize=8)
    savefig(fig,'Figure1','F1A_cohort','Clinical cohort','bulk/GSE159067_patient_scores.csv')
    boxplot_panel(d,'ORR',t,PRIMARY,'Figure1','F1B_response_modules','Pretreatment modules by objective response')
    roc_panel(d,'ORR',t,PRIMARY,'Figure1','F1C_response_ROC','Objective response')
    boxplot_panel(d,'HOT',t,PRIMARY,'Figure1','F1D_HOT_modules','Modules by author-defined HOT phenotype')
    roc_panel(d,'HOT',t,PRIMARY,'Figure1','F1E_HOT_ROC','HOT phenotype concordance')
    boxplot_panel(h,'R',ht,PRIMARY,'Figure6','F6A_response_modules','HPSCC: common-definition modules')
    roc_panel(h,'R',ht,PRIMARY+['CPS'],'Figure6','F6B_response_ROC','Author-provided response (R / NR)')
    corr=h[PRIMARY+['CPS','Chemokine_context']].corr(method='spearman')
    corr.to_csv(BULK/'HRA015910_correlations.csv')
    fig,ax=plt.subplots(figsize=(6,4.8),layout='constrained'); im=ax.imshow(corr,vmin=-1,vmax=1,cmap='RdBu_r')
    for i in range(len(corr)):
        for j in range(len(corr)): ax.text(j,i,f'{corr.iloc[i,j]:.2f}',ha='center',va='center',color='white' if abs(corr.iloc[i,j])>.7 else '#24313F',fontsize=8)
    labels=['AP','Cytotoxic','ECM','Activation - ECM','CPS','Chemokine']
    ax.set_xticks(range(len(corr)),labels,rotation=40,ha='right');ax.set_yticks(range(len(corr)),labels);ax.set_title('HPSCC immune-module concordance');fig.colorbar(im,ax=ax,shrink=.7,label='Spearman rho')
    savefig(fig,'Figure6','F6C_correlations','Immune module correlations','bulk/HRA015910_correlations.csv')
    fig,axes=plt.subplots(1,2,figsize=(9,3.6),layout='constrained')
    for ax,dataset in zip(axes,['GSE159067','HRA015910']):
        dd=pd.DataFrame(deltas);dd=dd.loc[(dd.dataset==dataset)&(dd.comparison=='Activation_minus_ECM')]
        for i,(_,r) in enumerate(dd.iterrows()): ax.errorbar(r.delta,i,xerr=[[r.delta-r.ci_low],[r.ci_high-r.delta]],fmt='o',color='#B95C70',capsize=3)
        ax.axvline(0,c='#888888',ls='--');ax.set_yticks(range(len(dd)),['vs '+x for x in dd.reference]);ax.set(xlabel='Paired delta AUC (95% bootstrap CI)',title=dataset)
    savefig(fig,'Supplementary','SB1_auc_increment','Bulk incremental discrimination','bulk/paired_auc_increments.csv')
    pd.DataFrame(PANEL_ROWS).to_csv(OUT/'bulk_panel_manifest.csv',index=False)
    pd.DataFrame(MANIFEST).to_csv(OUT/'input_manifest_bulk.csv',index=False)
    (OUT/'bulk_score_definitions.json').write_text(json.dumps({'version':'V4_harmonized_retrospective_audit','seed':SEED,'bootstrap':NBOOT,'permutations':NPERM,'genes':GENES,'formula':'mean gene-wise z scores -> module-wise z; (zAP+zCytotoxic-zECM)/3','minimum_coverage':'all available nonconstant targets; explicitly disclose 6/13 AP and 1/8 MHCII_core in GSE159067; core cannot be called MHCII validation','HRA_units':'processed nonnegative expression; original manuscript describes FPKM, supplied CSV lacks explicit units','not_prospectively_prespecified':True},indent=2),encoding='utf-8')
    (OUT/'bulk/environment.json').write_text(json.dumps({'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'pandas':pd.__version__,'matplotlib':matplotlib.__version__},indent=2),encoding='utf-8')
    print(alltests.loc[alltests.module.isin(PRIMARY+['CPS']),['dataset','endpoint','module','n','auc','ci_low','ci_high','permutation_p']].to_string(index=False))
    print('Bulk script complete; run run_survival_v4.R then finish_bulk_figures_v4.py')

if __name__=='__main__': main()
