"""Aggregate selected genes across cells, then give each donor equal weight."""
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parents[1]; R=D.parents[1]
O=D/'analysis'; O.mkdir(exist_ok=True)
F=D/'figures'; F.mkdir(exist_ok=True)
six='STAT1 IRF1 IFNG CXCL9 CXCL10 CD74'.split()
core='CD74 HLA-DRA HLA-DRB1 HLA-DPA1 HLA-DPB1 HLA-DQA1 HLA-DQB1 CIITA'.split()
full=six+core[1:]
def aggregate_pre():
    md=pd.read_csv(R/'data/GSE301741/gse301741_seurat_metadata_full.csv',low_memory=False)
    md=md.rename(columns={md.columns[0]:'cell_id'}).query("treatment=='pre'")
    assert md.cell_id.is_unique
    rows=[]
    for sample,m in md.groupby('sample'):
        path,=(R/'data/GSE301741/raw').glob('*_'+sample.split('-',1)[1]+'_filtered_feature_bc_matrix.h5')
        with h5py.File(path) as f:
            g=f['matrix']; names=g['features/name'].asstr()[:].tolist(); bars=pd.Index(g['barcodes'].asstr()[:])
            ids=bars.get_indexer(m.cell_id.str.split('-P').str[0]); keep=ids>=0
            a=sparse.csc_matrix((g['data'][:],g['indices'][:],g['indptr'][:]),shape=tuple(g['shape'][:]))[:,ids[keep]]
            totals=np.asarray(a.sum(axis=0)).ravel(); assert np.all(totals==m.nCount_RNA.to_numpy()[keep])
            x=np.log1p(1e4*a[[names.index(k) for k in full]].toarray()/totals)
            row=m.loc[keep,['Patient','Refined_Celltype']].copy()
            for label,gg in [('Panel six',six),('Full AP',full),('MHC-II core',core)]:
                row[label]=x[[full.index(k) for k in gg]].mean(axis=0)
            rows.append(row)
    c=pd.concat(rows)
    a=c.groupby(['Patient','Refined_Celltype']).agg(**{k:(k,'mean') for k in c.columns[2:]},cells=('Patient','size')).reset_index()
    a.to_csv(O/'pretreatment_by_patient_lineage.csv',index=False)
    eligible=a[a.cells>=10]
    s=eligible.groupby('Refined_Celltype').agg(**{k:(k,'median') for k in c.columns[2:]},donors=('Patient','size')).reset_index()
    s.to_csv(O/'pretreatment_lineage_summary.csv',index=False)
    print('Pre',len(c),len(md),c.Patient.nunique());print(s.to_string(index=False))
    return s
def marker():
    genes='CD3D CD3E TRAC NKG7 LST1 TYROBP FCER1G C1QA CD74 HLA-DRA'.split()
    p=R/'data/GSE290927/GSE290927_LSCC_LSCCP_annotated_manualQA_log1p.h5ad'
    with h5py.File(p) as f:
        def cat(k):
            g=f['obs/'+k];return g['categories'].asstr()[:][g['codes'][:]]
        auto=cat('auto_major_celltype'); final=cat('major_celltype'); clusters=cat('leiden')
        pv=f['obs/pair_id'][:]; names=f['var/_index/values'].asstr()[:].tolist()
        mat=f['X']; ptr=mat['indptr'][:]; idx=[names.index(v) for v in genes]
        x=np.zeros((len(auto),len(idx)),np.float32)
        for i in range(0,len(auto),3000):
            j=min(i+3000,len(auto)); sl=slice(ptr[i],ptr[j])
            t=sparse.csr_matrix((mat['data'][sl],mat['indices'][sl],ptr[i:j+1]-ptr[i]),shape=(j-i,len(names)))
            x[i:j]=t[:,idx].toarray()
    changed=np.isin(auto,['T cell','NK cell'])&(final=='Myeloid'); assert changed.sum()==19720
    label=np.where(changed,np.char.add('Reassigned cl. ',clusters.astype(str)),np.where(final==auto,final,'Other'))
    take=changed|np.isin(label,['T cell','NK cell','Myeloid'])
    long=pd.DataFrame(x[take],columns=genes).assign(pair=pv[take],group=label[take])
    a=long.groupby(['group','pair'])[genes].mean(); a.to_csv(O/'marker_by_pair_cluster.csv')
    s=a.groupby('group').median()
    for k in genes:s[k+'_pct']=long.assign(positive=long[k]>0).groupby(['group','pair']).positive.mean().groupby('group').median()*100
    s['cells']=long.groupby('group').size();s['pairs']=a.groupby('group').size()
    s.to_csv(O/'marker_evidence.csv')
    print(s[['cells','pairs','CD3D','LST1','TYROBP']])
    return s,genes
def plots(s,m,genes):
    fig,axs=plt.subplots(1,3,figsize=(10,6),sharey=True,layout='constrained')
    raw=pd.read_csv(O/'pretreatment_by_patient_lineage.csv').query('cells>=10')
    order=s.sort_values('Full AP').Refined_Celltype
    for ax,k in zip(axs,['Panel six','Full AP','MHC-II core']):
        for i,l in enumerate(order):
            v=raw.loc[raw.Refined_Celltype==l,k];ax.scatter(v,np.full(len(v),i),s=10,color='#a1abb0',alpha=.7);ax.plot(v.median(),i,'D',color='#125e69',markersize=4)
        ax.set(yticks=range(len(order)),yticklabels=order,title=k,xlabel='Mean log-normalized expression',xlim=(-.1,4.6))
        ax.spines[['top','right']].set_visible(False)
    save(fig,'Supplementary_Figure_S7')
    fig,ax=plt.subplots(figsize=(9.5,4.1),layout='constrained')
    for i,(l,row) in enumerate(m.iterrows()):
        artist=ax.scatter(range(len(genes)),[i]*len(genes),c=row[genes].values.astype(float),s=2+row[[k+'_pct' for k in genes]].values.astype(float)*2,cmap='viridis',vmin=0,vmax=m[genes].max().max(),edgecolors='#484848',linewidths=.35)
    ax.set(xticks=range(len(genes)),xticklabels=genes,yticks=range(len(m)),yticklabels=m.index.tolist(),ylim=(-.6,len(m)-.4))
    fig.colorbar(artist,ax=ax,label='Median patient mean expression');ax.set_xlabel('Dot area indicates fraction of cells expressing the marker')
    save(fig,'Supplementary_Figure_S8')
def save(fig,name):
    fig.savefig(F/(name+'.pdf'));fig.savefig(F/(name+'.tif'),dpi=320,pil_kwargs={'compression':'tiff_lzw'});plt.close(fig)
if __name__=='__main__':
    s=aggregate_pre();m,g=marker();plots(s,m,g)

