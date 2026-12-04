from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.metrics import roc_curve,roc_auc_score
from PIL import Image
D=Path(__file__).resolve().parents[1];R=D.parents[1];F=D/'figures';B=R/'results/project_review_v4/bulk'
mods=['AP','Cytotoxic','ECM','Activation_minus_ECM'];labels=['AP','Cytotoxic','ECM','Act - ECM']
colors=['#24628c','#007455','#ad5d16','#6e5093'];styles=['-','--','-.',':'];markers=['o','s','^','D']
mpl.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titlelocation':'left','pdf.fonttype':42,'font.family':'DejaVu Sans'})
def save(fig,name):
    fig.savefig(F/(name+'.pdf'));fig.savefig(F/(name+'.tif'),dpi=450,pil_kwargs={'compression':'tiff_lzw'})
    fig.savefig(F/(name+'_preview.png'),dpi=105);plt.close(fig)
def clinical():
    d=pd.read_csv(B/'GSE159067_patient_scores.csv')
    t=pd.read_csv(B/'GSE159067_KM_curve_data.csv');risk=pd.read_csv(B/'GSE159067_risk_tables.csv'); hr=pd.read_csv(B/'GSE159067_continuous_cox.csv')
    fig=plt.figure(figsize=(11,13.1),layout='constrained');outer=fig.add_gridspec(4,1,height_ratios=[.72,1.05,1.68,1.02])
    top=outer[0].subgridspec(1,3,width_ratios=[.75,1.25,1]); rng=np.random.default_rng(20261202)
    ax=fig.add_subplot(top[0]);ax.barh([0,1],[11,91],color=['#12677a','#a5a9ab']);ax.set(yticks=[0,1],yticklabels=['CR/PR','SD/PD'],xlabel='Patients',xlim=(0,109));ax.set_title('A   Objective response')
    for j,n in enumerate([11,91]):ax.text(n+2,j,str(n),va='center')
    def boxes(ax,ep,title):
        for j,m in enumerate(mods):
            for v in [0,1]:
                vals=d.loc[d[ep]==v,m];x=j+(v-.5)*.36
                b=ax.boxplot([vals],positions=[x],widths=.29,patch_artist=True,showfliers=False,manage_ticks=False,medianprops={'color':'#1b1b1b'},boxprops={'facecolor':colors[j] if v else 'white','edgecolor':colors[j]})
                ax.scatter(x+rng.uniform(-.052,.052,len(vals)),vals,s=3,color='#424242',alpha=.35,zorder=3)
        ax.set(xticks=range(4),xticklabels=labels,ylabel='Module score');ax.tick_params(axis='x',labelsize=8);ax.set_title(title)
        ax.legend(handles=[Line2D([],[],color='#333',marker='s',ls='',mfc=c,label=n) for c,n in zip(['white','#666'],['SD/PD','CR/PR'] if ep=='ORR' else ['Cold','Hot'])],fontsize=8,frameon=False,ncol=2,loc='upper right')
    def roc(ax,ep,title):
        for j,m in enumerate(mods):
            x,y,_=roc_curve(d[ep],d[m]);ax.plot(x,y,color=colors[j],ls=styles[j],label=f'{labels[j]}  {roc_auc_score(d[ep],d[m]):.3f}')
        ax.plot([0,1],[0,1],':',color='#aaa',lw=.8);ax.legend(loc='lower right',fontsize=8,frameon=False);ax.set(xlabel='1 - specificity',ylabel='Sensitivity',xlim=(0,1),ylim=(0,1.03));ax.set_title(title)
    boxes(fig.add_subplot(top[1]),'ORR','B   Scores by response');roc(fig.add_subplot(top[2]),'ORR','C   Response discrimination')
    row=outer[1].subgridspec(1,2);boxes(fig.add_subplot(row[0]),'HOT','D   Scores by immune phenotype');roc(fig.add_subplot(row[1]),'HOT','E   Immune phenotype discrimination')
    mid=outer[2].subgridspec(2,1,hspace=.08)
    for i,ep in enumerate(['os','pfs']):
        strip=mid[i].subgridspec(2,4,height_ratios=[1,.47],hspace=.02)
        for j,m in enumerate(mods):
            ax=fig.add_subplot(strip[0,j]);ar=fig.add_subplot(strip[1,j]); ar.axis('off')
            ax.set_title((('F   OS | ' if i==0 else 'G   PFS | ') if j==0 else '')+labels[j],fontsize=11)
            for g,ls,c in [('Low','--','#666'),('High','-',colors[j])]:
                h=t[(t.endpoint==ep)&(t.module==m)&(t.group==g)]
                x=np.r_[0,h.time]; y=np.r_[1,h.survival]
                ax.step(x,y,where='post',color=c,ls=ls,lw=1.4)
                ax.fill_between(x,np.r_[1,h.lower],np.r_[1,h.upper],step='post',color=c,alpha=.09)
                censors=h[h.n_censor>0];ax.plot(censors.time,censors.survival,'+',ms=3,color=c)
            ax.set(xlim=(0,48),ylim=(0,1.03),xticks=[0,12,24,48],yticks=[0,.5,1]);ax.tick_params(labelsize=8)
            if j==0:ax.set_ylabel('Survival')
            data=[]
            for g in ['Low','High']:
                h=risk[(risk.endpoint==ep)&(risk.module==m)&(risk.group==g)].set_index('time')
                data.append([g]+[str(h.loc[k,'n_risk']) for k in [0,12,24,48]])
            tab=ar.table(cellText=data,colLabels=['Risk','0','12','24','48'],cellLoc='center',bbox=[0,.01,1,.95],edges='open')
            tab.auto_set_font_size(False);tab.set_fontsize(10)
    bot=outer[3].subgridspec(1,2)
    for i,ep in enumerate(['os','pfs']):
        ax=fig.add_subplot(bot[i]);ax.axvline(1,ls=':',color='#777')
        for j,m in enumerate(mods):
            for off,style,mark in [(-.12,'unadjusted','o'),(.12,'age_line','D')]:
                r=hr.query('endpoint==@ep and module==@m and adjustment==@style').iloc[0]
                ax.errorbar(r.HR,3-j+off,xerr=[[r.HR-r.ci_low],[r.ci_high-r.HR]],fmt=mark,ms=5,color=colors[j] if off>0 else '#666',capsize=2)
        ax.set(yticks=range(4),yticklabels=labels[::-1],xlabel='Hazard ratio per SD (95% CI)',xscale='log',ylim=(-.55,3.55))
        ax.set_title(('H   ' if i==0 else '')+ep.upper()+' | Continuous scores')
        ax.legend(handles=[Line2D([],[],color='#555',marker=mk,ls='',label=lab) for mk,lab in [('o','Unadjusted'),('D','Age and treatment line')]],frameon=False,fontsize=8,loc='lower right')
    save(fig,'Figure1')
def pathology():
    im=Image.open(D/'analysis/source_Fig2.png').convert('RGB');w,h=im.size
    fig=plt.figure(figsize=(8.3,7.6),layout='constrained');gs=fig.add_gridspec(2,4,height_ratios=[2.4,1])
    ax=fig.add_subplot(gs[0,:]);ax.imshow(im.crop((0,0,round(w*.629),h)));ax.set_axis_off();ax.set_title('Source tissue image and segmentation mask')
    data=pd.read_csv(R/'results/project_review_v5/spatial/patient_source.csv')
    for i,name in enumerate(['PanCk','CD45','CD8','PD-L1']):
        ax=fig.add_subplot(gs[1,i])
        v=data[[name+'_Tumour_expression',name+'_TME_expression']].to_numpy()
        ax.plot([0,1],v.T,color='#899ba0',alpha=.4,lw=.8);ax.plot([0,1],np.median(v,axis=0),'-D',color='#146377')
        ax.set(xticks=[0,1],xticklabels=['Tumor','TME'],xlim=(-.2,1.2));ax.set_title(name)
        if i==0:ax.set_ylabel('Normalized protein signal')
    fig.supxlabel('Top: Sadeghirad et al., J Transl Med (2024), Fig. 2A,B. CC BY 4.0. Cropped.\nBottom: matched compartment measurements in 33 patients; not pixel intensities from the image.',fontsize=9)
    save(fig,'Supplementary_Figure_S9')
if __name__=='__main__':clinical();pathology()

