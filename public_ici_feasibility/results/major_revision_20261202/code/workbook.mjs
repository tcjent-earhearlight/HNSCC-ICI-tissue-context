import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {createRequire} from 'node:module';
import {execFileSync} from 'node:child_process';
const rt=process.env.CODEX_DEPS??path.join(process.env.HOME,'.cache/codex-runtimes/codex-primary-runtime/dependencies');
const req=createRequire(path.join(rt,'node/node_modules/anchor.cjs'));
const {Workbook,SpreadsheetFile}=await import(pathToFileURL(req.resolve('@oai/artifact-tool')).href);
const dir=path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const wb=Workbook.create();
const tabs=[
['Guide',null,''],['Assay coverage','assay_coverage','Measurement-specific membership and coverage. Names follow source definitions; not interchangeable across assays.'],
['Clinical correlations','main_correlations','Spearman correlation across 102 patients.'],['Clinical strata','clinical_strata','Median and quartiles by recorded status. Code values for tobacco are retained as supplied.'],
['Clinical OR','main_adjusted_OR','Each fit includes a single module and at most one additional covariate. Profile intervals are exploratory and unadjusted for the number of fits.'],
['Source by lineage','pretreatment_lineage_summary','Median of donor-lineage means with at least ten matched cells; units are mean log1p(CP10K).'],
['Source by donor','pretreatment_by_patient_lineage','Pretreatment public single-cell summaries. Groups below ten cells are recorded for transparency and excluded from displayed medians.'],
['Reassigned markers','marker_evidence','Donor medians of mean log expression; _pct gives donor median percent detected; pairs counts contributing donors.'],
['Spatial inference','spatial_inference','Two slopes plus intercept; Jeffrey-penalized fits, profile intervals, and BH q-values. ORR primary; DCR secondary.'],
['Spatial influence','spatial_influence','Minimum and maximum full joint-model ORs when each spatial patient is omitted.'],
['Internal diagnostics','model_diagnostics','Leave-one-out estimates, conditional on available processed assays. Brier is mean squared prediction error (lower is better); calibration slope ideal=1, intercept ideal=0.'],
];
for(const [name,file] of tabs){
  const s=wb.worksheets.add(name);let data;
  if(!file){data=[['Supplementary Table S13','How to read this workbook'],...tabs.slice(1).map(a=>[a[0],a[2]])];}
  else{
    const infile=path.join(dir,'analysis',file+'.csv');
    data=JSON.parse(execFileSync(path.join(rt,'python/bin/python3'),['-c','import json,sys,pandas as p;d=p.read_csv(sys.argv[1]);print(json.dumps([list(d.columns)]+json.loads(d.to_json(orient="values",double_precision=12))))',infile],{encoding:'utf-8'}));
  }
  let n=data.length,k=data[0].length;let range=s.getRangeByIndexes(0,0,n,k);range.values=data;
  const h=s.getRangeByIndexes(0,0,1,k);h.format.fill='#225269';h.format.font.color='#ffffff';h.format.font.bold=true;h.format.rowHeight=29;
  for(let j=0;j<k;j++){let len=Math.max(...data.map(r=>String(r[j]??'').length));let col=s.getRangeByIndexes(0,j,n,1);col.format.columnWidth=Math.min(Math.max(len+2,13),name==='Guide'?96:78);}
  if(n>1){s.getRangeByIndexes(1,0,n-1,k).format.wrapText=true;s.getRangeByIndexes(1,0,n-1,k).format.rowHeight=name==='Assay coverage'?44:name==='Guide'?34:27;}
  s.freezePanes.freezeRows(1);
}
const x=await SpreadsheetFile.exportXlsx(wb);await x.save(path.join(dir,'documents','Supplementary_Table_S13.xlsx'));

