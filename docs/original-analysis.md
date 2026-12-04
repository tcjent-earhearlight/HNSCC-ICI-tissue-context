# Original analysis workflows

## Layout and configuration

The public_ici_feasibility tree preserves sibling imports and relative locations of the original workflows. Historical version names in paths document analytical provenance, not competing clinical models. Replace /path/to/... placeholders with local, authorized locations before execution. These placeholders replace machine-specific paths only; scoring definitions and statistical operations are unchanged. Rscript must be on PATH. Python and R scripts may write derived results alongside their sources: use a dedicated working copy.

Python requires numpy, pandas, scipy, scikit-learn, statsmodels, matplotlib and openpyxl. Single-cell branches additionally require anndata, scanpy, harmonypy, infercnvpy, seaborn, h5py and their graph/UMAP dependencies. R requires survival, Matrix and SeuratObject. Recorded principal environments were Python 3.12.14 and R 4.6.1 with survival 3.8-6. This is not a complete tested dependency lockfile.

## Inputs and execution order

1. Clinical expression: place the public GSE159067 log2-CPM matrix and series metadata under data/. run_bulk_v4.py contains both clinical-cohort branches and requires authorized HRA expression/clinical inputs to execute its full main routine; it does not silently replace missing HRA data. Then run run_survival_v4.R. audit_hra_v5.py evaluates expression-scale sensitivity. HRA input schemas are GeneUID plus expression sample columns, and the Clinical_response worksheet keyed by Expression_Sample_ID; obtain the actual processed files from the original investigators. A repository raw-data approval is not a substitute for permission to use their processed files.
2. General clinical cohort: acquire the Xena HiSeqV2.gz, HNSC_clinicalMatrix and HNSC_survival.txt files under data/TCGA_HNSC/tcga_hnsc_xena/. Run the legacy preparation, then project_review_v4/tcga/run_tcga_v4.py, then V5 preparation and R models. GENCODE v44 is required by relevant gene mapping branches. Published molecular HPV calls must match the recorded resource; do not treat a newer upstream download as an exact reproduction of the fixed analysis.
3. Spatial protein: acquire GSE259280_norm_QC.csv.gz and the MINiML family XML under data/GSE259280/. Run spatial/run_v4_statistics.py before spatial/run_v5_spatial.py. firth_core.py supplies the fitted likelihood and profiles; validate_firth_R.R is an independent numerical check. These workflows start from deposited processed measurements and do not reconstruct the source study's protein normalization.
4. Perioperative single-cell: obtain the official GSE301741 annotated Seurat RDS and raw H5/contig inputs. Extract metadata, run the R response workflow, and then the raw-normalization verification. The normalization verification applies to matched barcodes, not a reconstruction of all original annotations.
5. Laryngeal single-cell: use the organized GSE290927 LSCC and LSCCP count-matrix directories. Run full_scanpy, the manual annotation correction, refined annotations, CNV-aware epithelial analysis and CNV sensitivity in that order. Cluster-number overrides reflect the reviewed historical clustering and require identity checks after a fresh rerun. Successful Scrublet processing is required to reproduce the reported QC counts; an exception fallback is not an equivalent completed analysis. The shared V4 singlecell_audit/recompute_audit.py requires outputs from both single-cell branches.
6. Exploratory cohorts: GSE226134 uses deposited normalized compartment workbooks with SegmentProperties, TargetCountMatrix and TargetProperties. GSE195832 uses its clinical metadata, symbol-count table and published CAF-marker workbook. The corresponding scripts and imported helpers are included so that negative findings are not omitted from the release.

## Reproduction scope

Historical reconciliation and snapshot checks reference previously generated outputs, including legacy score files, spatial protected_file_integrity.csv and V4 intermediates. Those data files are not bundled. Configure or reconstruct the required inputs, and distinguish a numerical reproduction from a historical file-integrity check. Some full entry points combine public and restricted branches. This archive does not claim these entry points run without the corresponding authorized files, or that all legacy checks are optional in the original implementation.

check_reported_statistics.py independently verifies the mean/contrast correlation, paired CNV comparison and two single-cell adjusted P-values from the supplementary tables. It requires numpy, pandas, scipy, statsmodels and openpyxl. Supply either the directory containing Supplementary_Table_S1.xlsx through Supplementary_Table_S12.xlsx or the original directory containing TableS1 through TableS12 CSV subdirectories:

```sh
python check_reported_statistics.py /path/to/supplementary_tables
```

This check is not a full raw-data reproduction. The full analysis requires the separately acquired inputs described above. The analysis source files and module definitions are unchanged from the archived implementation; the table-checking utility additionally supports the submission Excel workbooks.
