# HNSCC immune activation: cellular sources and spatial context

Analysis code accompanying **Cellular sources and spatial context of immune activation associated with immunotherapy outcomes in head and neck squamous cell carcinoma**.

The study compares tissue-level IFN/antigen-presentation, cytotoxic and stromal measurements across treatment settings. The paired spatial analysis separates the mean cytotoxic protein signal across two compartments from the within-patient tumor-minus-microenvironment contrast. These complementary datasets were not pooled into a single predictive model.

## Where to start

| Question or output | Source |
| --- | --- |
| Clinical response and survival in advanced HNSCC; neoadjuvant hypopharyngeal response | [Bulk scoring](public_ici_feasibility/results/project_review_v4/run_bulk_v4.py), [survival](public_ici_feasibility/results/project_review_v4/run_survival_v4.R) |
| Perioperative cellular states and T-cell receptors | [Single-cell and TCR workflow](public_ici_feasibility/scripts/run_gse301741_seurat_response_analysis.R) |
| Paired spatial proteins, objective response and disease control | [Compartment models](public_ici_feasibility/results/project_review_v5/spatial/run_v5_spatial.py) |
| Epithelial identity in paired laryngeal tissues | [CNV-aware analysis](public_ici_feasibility/scripts/run_gse290927_cnv_aware_epithelial.py) |
| General clinical and anatomical context | [TCGA clinical models](public_ici_feasibility/results/project_review_v5/tcga/models_v5.R) |
| Revision: clinical covariates, model diagnostics and comparison with CPS | [Revision clinical analyses](public_ici_feasibility/results/major_revision_20261202/code/clinical.py) |
| Revision: patient-lineage sources and marker reassignment (Figures S7/S8); compartment image and cohort measurements (S9) | [Lineage analysis](public_ici_feasibility/results/major_revision_20261202/code/lineages.py), [figures](public_ici_feasibility/results/major_revision_20261202/code/figures.py) |
| Final production styling for submitted Figures 1 and 5 | [Layout addendum](figure_production/README.md) |

See the [original analysis instructions](docs/original-analysis.md) for inputs and execution order, and the [revision instructions](docs/revision-analysis.md) for the additional analyses. Historical directory names are retained because scripts use their relative locations.

## Check selected reported statistics

With Python 3.12 and the manuscript supplementary workbooks downloaded separately, run from the repository root:

```sh
python -m pip install -r requirements-check.txt
python check_reported_statistics.py /path/to/Supplementary_tables
```

This compact check reads supplementary workbooks S4, S6 and S7. It verifies the mean/contrast correlation (approximately -0.113), paired epithelial CNV test (P = 0.001953125), and the presence of the reported adjusted P values (approximately 0.510 and 0.788) in their comparison families. It neither fits the complete models nor requires access to the investigator-shared hypopharyngeal tables. The requirements file is for this check, not all workflows.

## Data access and scope

- Public source series: [GSE159067](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE159067), [GSE301741](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE301741), [GSE259280](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE259280) and [GSE290927](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE290927). Clinical background analyses used TCGA-HNSC; exploratory analyses of GSE195832 and GSE226134 are retained.
- [HRA015910](https://ngdc.cncb.ac.cn/gsa-human/browse/HRA015910) is controlled access. The original investigators separately shared processed RNA profiles and response annotations for secondary analysis and publication of aggregate findings. **The expression matrix, clinical response table and derived patient-level scores are not distributed here.** Request the processed files from the original investigators; permission for repository raw data does not automatically grant access to those files.
- The only CSV distributed in this repository is a three-row list of shared, measurable genes. The accompanying JSON is a score-definition file, not patient data. Table workbooks, clinical records, tissue images and expression matrices are not included.
- This is the source used for a retrospective analysis, not a turnkey end-to-end pipeline. Some historical scripts require prior intermediate outputs and local configuration. The final layout script requires the matching production artwork and does not re-estimate the statistics; the optional JavaScript workbook exporter is not needed to calculate them.

