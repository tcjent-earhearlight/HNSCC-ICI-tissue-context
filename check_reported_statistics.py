"""Check reported statistics from the supplied supplementary tables."""
from pathlib import Path
import argparse
import pandas as pd
from scipy.stats import pearsonr, wilcoxon
from statsmodels.stats.multitest import multipletests

p=argparse.ArgumentParser();p.add_argument('supplement',type=Path);a=p.parse_args()

def read_table(group, filename):
    csv_path = a.supplement / group / filename
    if csv_path.exists():
        return pd.read_csv(csv_path)
    workbook = a.supplement / ('Supplementary_Table_' + group.removeprefix('Table') + '.xlsx')
    index = pd.read_excel(workbook, sheet_name='Contents', header=7)
    matches = index.loc[index['Source CSV'] == filename, 'Worksheet']
    if len(matches) != 1:
        raise ValueError(f'Expected one worksheet for {filename}, found {len(matches)}')
    return pd.read_excel(workbook, sheet_name=matches.iloc[0])

s=read_table('TableS6', 'mean_contrast_source.csv')
r=pearsonr(s.overall_cytotoxicity,s.tumor_minus_TME_cytotoxicity).statistic
assert abs(r+0.11302760104683948)<1e-10
c=read_table('TableS7', 'CNV_burden_paired_source.csv')
w=wilcoxon(c.median_cnv_tumor,c.median_cnv_adjacent,method='exact').pvalue
assert abs(w-0.001953125)<1e-12
print('Mean/contrast r:',r,'CNV paired P:',w)
for name,count,target in [('S04c_posttreatment_response_tests.csv',16,.509502325980876),('delta_tests.csv',15,.7882561302043637)]:
    d=read_table('TableS4', name)
    pcol=next(x for x in ['wilcox_p','p','p_value','p_mannwhitney','mw_p'] if x in d.columns)
    q=multipletests(d[pcol],method='fdr_bh')[1]
    assert len(d)==count and min(abs(q-target))<1e-10
    print(name,'family n=',count,'target q reproduced')
