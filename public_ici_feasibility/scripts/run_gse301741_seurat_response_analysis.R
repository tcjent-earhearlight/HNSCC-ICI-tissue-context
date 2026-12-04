#!/usr/bin/env Rscript

options(stringsAsFactors = FALSE)

root <- normalizePath("public_ici_feasibility", mustWork = TRUE)
local_lib <- file.path(root, "r_libs")
if (dir.exists(local_lib)) .libPaths(c(local_lib, .libPaths()))

suppressPackageStartupMessages({
  library(Matrix)
  library(SeuratObject)
})

rds_path <- file.path(root, "data", "GSE301741", "GSE301741_Seurat_Object_QCpass_137020cells_withMetaData.rds")
out_dir <- file.path(root, "results", "gse301741_seurat_response")
source_dir <- file.path(root, "figure_source_tables", "gse301741_seurat_response")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(source_dir, recursive = TRUE, showWarnings = FALSE)

signatures <- list(
  ifn_mhcii = c("HLA-DRA", "HLA-DRB1", "HLA-DPA1", "HLA-DPB1", "HLA-DQA1", "HLA-DQB1", "CD74", "STAT1", "IRF1", "IFI27", "IFITM1", "CXCL10", "CIITA"),
  mhcii_core = c("HLA-DRA", "HLA-DRB1", "HLA-DPA1", "HLA-DPB1", "CD74", "CIITA"),
  cytotoxic = c("CD8A", "CD8B", "GZMB", "GZMA", "PRF1", "NKG7", "GNLY", "IFNG"),
  ecm_broad = c("COL1A1", "COL1A2", "COL3A1", "FN1", "POSTN", "ACTA2", "TAGLN", "DCN", "LUM"),
  ecm_compact = c("COL17A1", "MMP1", "TTN", "GPNMB")
)

zscore <- function(x) {
  sx <- stats::sd(x, na.rm = TRUE)
  if (!is.finite(sx) || sx == 0) return(rep(NA_real_, length(x)))
  (x - mean(x, na.rm = TRUE)) / sx
}

auc_rank <- function(y, score) {
  ok <- is.finite(score) & !is.na(y)
  y <- as.integer(y[ok])
  score <- score[ok]
  n1 <- sum(y == 1L)
  n0 <- sum(y == 0L)
  if (n1 == 0 || n0 == 0) return(NA_real_)
  ranks <- rank(score, ties.method = "average")
  (sum(ranks[y == 1L]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

response_test <- function(df, metric, analysis) {
  x <- df[, c("Patient", "outcome", "response_group", metric), drop = FALSE]
  names(x)[4] <- "value"
  x <- x[is.finite(x$value) & !is.na(x$response_group), , drop = FALSE]
  tab <- table(x$response_group)
  p <- if (length(tab) == 2 && min(tab) > 0) {
    suppressWarnings(wilcox.test(value ~ response_group, data = x, exact = FALSE)$p.value)
  } else NA_real_
  data.frame(
    analysis = analysis,
    metric = metric,
    n_total = nrow(x),
    n_nonresponder = sum(x$response_group == "Non-responder"),
    n_responder = sum(x$response_group == "Responder"),
    median_nonresponder = if (any(x$response_group == "Non-responder")) median(x$value[x$response_group == "Non-responder"]) else NA_real_,
    median_responder = if (any(x$response_group == "Responder")) median(x$value[x$response_group == "Responder"]) else NA_real_,
    response_auc = auc_rank(as.integer(x$response_group == "Responder"), x$value),
    wilcox_p = p,
    stringsAsFactors = FALSE
  )
}

bh <- function(p) {
  out <- rep(NA_real_, length(p))
  ok <- is.finite(p)
  out[ok] <- p.adjust(p[ok], method = "BH")
  out
}

message("Reading official Seurat object: ", rds_path)
obj <- readRDS(rds_path)
md <- obj[[]]
expr <- LayerData(obj[["RNA"]], layer = "counts")

# The official object also retains a large raw-count layer. After extracting the
# normalized sparse matrix and metadata, release it before computing scores.
rm(obj)
invisible(gc())

stopifnot(ncol(expr) == nrow(md))
stopifnot(all(c("Patient", "treatment", "outcome", "Refined_Celltype", "Subtype", "CDR3") %in% colnames(md)))

gene_names <- toupper(rownames(expr))
coverage <- do.call(rbind, lapply(names(signatures), function(nm) {
  present <- intersect(signatures[[nm]], gene_names)
  data.frame(
    signature = nm,
    n_defined = length(signatures[[nm]]),
    n_present = length(present),
    present_genes = paste(present, collapse = ";"),
    missing_genes = paste(setdiff(signatures[[nm]], present), collapse = ";"),
    stringsAsFactors = FALSE
  )
}))
write.csv(coverage, file.path(out_dir, "S01_signature_gene_coverage.csv"), row.names = FALSE)

score_mat <- sapply(names(signatures), function(nm) {
  idx <- which(gene_names %in% signatures[[nm]])
  if (!length(idx)) return(rep(NA_real_, ncol(expr)))
  lib <- pmax(as.numeric(md$nCount_RNA), 1)
  block <- expr[idx, , drop = FALSE]
  block <- t(t(block) / lib) * 1e4
  Matrix::colMeans(log1p(block))
})
score_mat <- as.data.frame(score_mat, check.names = FALSE)

cells <- cbind(
  md[, c("sample", "Patient", "treatment", "outcome", "sorting", "lib_type", "Initial_Celltype", "Refined_Celltype", "Subtype", "CDR3"), drop = FALSE],
  score_mat
)
cells$response_group <- ifelse(cells$outcome %in% c("mPR", "PR"), "Responder", "Non-responder")
cells$response_group <- factor(cells$response_group, levels = c("Non-responder", "Responder"))

lineage_map <- list(
  malignant = cells$Refined_Celltype == "Cancer cell",
  cd8 = cells$Refined_Celltype == "CD8",
  fibroblast = cells$Refined_Celltype %in% c("Fibroblast", "Myofibroblast")
)

patient_keys <- unique(cells[, c("Patient", "treatment", "outcome", "response_group")])
patient_keys <- patient_keys[order(patient_keys$Patient, patient_keys$treatment), ]

summarize_lineage <- function(mask, prefix) {
  d <- cells[mask & !is.na(mask), , drop = FALSE]
  if (!nrow(d)) return(data.frame())
  split_d <- split(seq_len(nrow(d)), interaction(d$Patient, d$treatment, drop = TRUE, lex.order = TRUE))
  rows <- lapply(split_d, function(ii) {
    z <- d[ii, , drop = FALSE]
    data.frame(
      Patient = z$Patient[1],
      treatment = z$treatment[1],
      n_cells = nrow(z),
      ifn_mhcii = mean(z$ifn_mhcii, na.rm = TRUE),
      mhcii_core = mean(z$mhcii_core, na.rm = TRUE),
      cytotoxic = mean(z$cytotoxic, na.rm = TRUE),
      ecm_broad = mean(z$ecm_broad, na.rm = TRUE),
      ecm_compact = mean(z$ecm_compact, na.rm = TRUE),
      stringsAsFactors = FALSE
    )
  })
  out <- do.call(rbind, rows)
  names(out)[-(1:2)] <- paste0(prefix, "_", names(out)[-(1:2)])
  out
}

patient_time <- patient_keys
for (nm in names(lineage_map)) {
  z <- summarize_lineage(lineage_map[[nm]], nm)
  patient_time <- merge(patient_time, z, by = c("Patient", "treatment"), all.x = TRUE, sort = FALSE)
}

subtype_summary <- do.call(rbind, lapply(split(seq_len(nrow(cells)), interaction(cells$Patient, cells$treatment, drop = TRUE, lex.order = TRUE)), function(ii) {
  z <- cells[ii, , drop = FALSE]
  malignant_n <- sum(z$Refined_Celltype == "Cancer cell", na.rm = TRUE)
  cd8_n <- sum(z$Refined_Celltype == "CD8", na.rm = TRUE)
  data.frame(
    Patient = z$Patient[1],
    treatment = z$treatment[1],
    malignant_n = malignant_n,
    malignant_immune_fraction = if (malignant_n) sum(z$Subtype == "Cancer_Immune", na.rm = TRUE) / malignant_n else NA_real_,
    malignant_pemt_fraction = if (malignant_n) sum(z$Subtype == "Cancer_pEMT", na.rm = TRUE) / malignant_n else NA_real_,
    cd8_n = cd8_n,
    cd8_effector_fraction = if (cd8_n) sum(z$Subtype == "CD8_Effector", na.rm = TRUE) / cd8_n else NA_real_,
    cd8_tcr_signaling_fraction = if (cd8_n) sum(z$Subtype == "CD8_TCR-Signaling", na.rm = TRUE) / cd8_n else NA_real_,
    cd8_interferon_fraction = if (cd8_n) sum(z$Subtype == "CD8_Interferon", na.rm = TRUE) / cd8_n else NA_real_,
    cd8_exhausted_fraction = if (cd8_n) sum(z$Subtype == "CD8_Exhausted", na.rm = TRUE) / cd8_n else NA_real_,
    stringsAsFactors = FALSE
  )
}))
patient_time <- merge(patient_time, subtype_summary, by = c("Patient", "treatment"), all.x = TRUE, sort = FALSE)

tcr_rows <- lapply(split(seq_len(nrow(cells)), interaction(cells$Patient, cells$treatment, drop = TRUE, lex.order = TRUE)), function(ii) {
  z <- cells[ii, , drop = FALSE]
  keep <- !is.na(z$CDR3) & nzchar(z$CDR3)
  clones <- z$CDR3[keep]
  counts <- sort(table(clones), decreasing = TRUE)
  n <- length(clones)
  freqs <- as.numeric(counts) / max(n, 1)
  entropy <- if (length(freqs)) -sum(freqs * log(freqs)) else NA_real_
  clonality <- if (length(counts) > 1) 1 - entropy / log(length(counts)) else if (length(counts) == 1) 1 else NA_real_
  data.frame(
    Patient = z$Patient[1], treatment = z$treatment[1],
    tcr_cells = n, unique_clonotypes = length(counts),
    top_clonotype_fraction = if (length(freqs)) max(freqs) else NA_real_,
    expanded_fraction_ge2 = if (n) sum(counts[counts >= 2]) / n else NA_real_,
    expanded_fraction_ge5 = if (n) sum(counts[counts >= 5]) / n else NA_real_,
    normalized_clonality = clonality,
    stringsAsFactors = FALSE
  )
})
tcr_summary <- do.call(rbind, tcr_rows)
patient_time <- merge(patient_time, tcr_summary, by = c("Patient", "treatment"), all.x = TRUE, sort = FALSE)

write.csv(patient_time, file.path(out_dir, "S02_patient_timepoint_scores.csv"), row.names = FALSE)

pre <- patient_time[patient_time$treatment == "pre", , drop = FALSE]
pre$response_group <- factor(pre$response_group, levels = c("Non-responder", "Responder"))

pre$malignant_ifn_mhcii_z <- zscore(pre$malignant_ifn_mhcii)
pre$cd8_cytotoxic_z <- zscore(pre$cd8_cytotoxic)
pre$fibroblast_ecm_broad_z <- zscore(pre$fibroblast_ecm_broad)
pre$fibroblast_ecm_compact_z <- zscore(pre$fibroblast_ecm_compact)
pre$activation_score <- rowMeans(cbind(pre$malignant_ifn_mhcii_z, pre$cd8_cytotoxic_z), na.rm = FALSE)
pre$activation_minus_broad_ecm <- pre$activation_score - pre$fibroblast_ecm_broad_z
pre$activation_minus_compact_ecm <- pre$activation_score - pre$fibroblast_ecm_compact_z

baseline_metrics <- c(
  "malignant_ifn_mhcii", "malignant_mhcii_core", "malignant_immune_fraction",
  "cd8_cytotoxic", "cd8_effector_fraction", "cd8_tcr_signaling_fraction",
  "cd8_interferon_fraction", "cd8_exhausted_fraction",
  "fibroblast_ecm_broad", "fibroblast_ecm_compact",
  "activation_score", "activation_minus_broad_ecm", "activation_minus_compact_ecm",
  "top_clonotype_fraction", "expanded_fraction_ge2", "normalized_clonality"
)
baseline_tests <- do.call(rbind, lapply(baseline_metrics, function(m) response_test(pre, m, "pretreatment")))
baseline_tests$fdr <- bh(baseline_tests$wilcox_p)
write.csv(pre, file.path(out_dir, "S03_pretreatment_patient_scores.csv"), row.names = FALSE)
write.csv(baseline_tests, file.path(out_dir, "S04_pretreatment_response_tests.csv"), row.names = FALSE)

post <- patient_time[patient_time$treatment == "post", , drop = FALSE]
post$response_group <- factor(post$response_group, levels = c("Non-responder", "Responder"))
post$malignant_ifn_mhcii_z <- zscore(post$malignant_ifn_mhcii)
post$cd8_cytotoxic_z <- zscore(post$cd8_cytotoxic)
post$fibroblast_ecm_broad_z <- zscore(post$fibroblast_ecm_broad)
post$fibroblast_ecm_compact_z <- zscore(post$fibroblast_ecm_compact)
post$activation_score <- rowMeans(cbind(post$malignant_ifn_mhcii_z, post$cd8_cytotoxic_z), na.rm = FALSE)
post$activation_minus_broad_ecm <- post$activation_score - post$fibroblast_ecm_broad_z
post$activation_minus_compact_ecm <- post$activation_score - post$fibroblast_ecm_compact_z
post_tests <- do.call(rbind, lapply(baseline_metrics, function(m) response_test(post, m, "posttreatment")))
post_tests$fdr <- bh(post_tests$wilcox_p)
write.csv(post, file.path(out_dir, "S04b_posttreatment_patient_scores.csv"), row.names = FALSE)
write.csv(post_tests, file.path(out_dir, "S04c_posttreatment_response_tests.csv"), row.names = FALSE)

wide <- merge(
  patient_time[patient_time$treatment == "pre", ],
  patient_time[patient_time$treatment == "post", ],
  by = "Patient", suffixes = c("_pre", "_post"), all = FALSE
)
wide$outcome <- wide$outcome_pre
wide$response_group <- factor(as.character(wide$response_group_pre), levels = c("Non-responder", "Responder"))

delta_metrics <- intersect(baseline_metrics, sub("_pre$", "", names(wide)[grepl("_pre$", names(wide))]))
for (m in delta_metrics) {
  wide[[paste0(m, "_delta")]] <- wide[[paste0(m, "_post")]] - wide[[paste0(m, "_pre")]]
}

tcr_pair_rows <- lapply(unique(wide$Patient), function(patient) {
  p <- cells[cells$Patient == patient & !is.na(cells$CDR3) & nzchar(cells$CDR3), , drop = FALSE]
  pre_clones <- table(p$CDR3[p$treatment == "pre"])
  post_clones <- table(p$CDR3[p$treatment == "post"])
  shared <- intersect(names(pre_clones), names(post_clones))
  post_total <- sum(post_clones)
  pre_total <- sum(pre_clones)
  shared_post_fraction <- if (post_total) sum(post_clones[shared]) / post_total else NA_real_
  shared_pre_fraction <- if (pre_total) sum(pre_clones[shared]) / pre_total else NA_real_
  shared_log2_fc <- if (length(shared)) median(log2((as.numeric(post_clones[shared]) / post_total + 1e-5) / (as.numeric(pre_clones[shared]) / pre_total + 1e-5))) else NA_real_
  data.frame(
    Patient = patient,
    shared_clonotypes = length(shared),
    shared_pre_fraction = shared_pre_fraction,
    shared_post_fraction = shared_post_fraction,
    shared_clonotype_median_log2fc = shared_log2_fc,
    stringsAsFactors = FALSE
  )
})
tcr_pairs <- do.call(rbind, tcr_pair_rows)
wide <- merge(wide, tcr_pairs, by = "Patient", all.x = TRUE, sort = FALSE)

delta_test_metrics <- c(paste0(delta_metrics, "_delta"), "shared_post_fraction", "shared_clonotype_median_log2fc")
delta_tests <- do.call(rbind, lapply(delta_test_metrics, function(m) response_test(wide, m, "post_minus_pre")))
delta_tests$fdr <- bh(delta_tests$wilcox_p)
write.csv(wide, file.path(out_dir, "S05_paired_patient_deltas_and_tcr.csv"), row.names = FALSE)
write.csv(delta_tests, file.path(out_dir, "S06_delta_response_tests.csv"), row.names = FALSE)

composition <- as.data.frame(table(
  Patient = cells$Patient,
  treatment = cells$treatment,
  response_group = cells$response_group,
  refined_celltype = cells$Refined_Celltype,
  useNA = "no"
))
composition <- composition[composition$Freq > 0, ]
composition$within_patient_time_fraction <- ave(composition$Freq, composition$Patient, composition$treatment, FUN = function(x) x / sum(x))
write.csv(composition, file.path(out_dir, "S07_celltype_composition_descriptive_only.csv"), row.names = FALSE)

top_pre <- baseline_tests[order(baseline_tests$wilcox_p), ]
top_post <- post_tests[order(post_tests$wilcox_p), ]
top_delta <- delta_tests[order(delta_tests$wilcox_p), ]
fmt <- function(x) ifelse(is.finite(x), formatC(x, digits = 3, format = "f"), "NA")
lines <- c(
  "# GSE301741 official Seurat response analysis",
  "",
  "## Cohort and grain",
  "",
  sprintf("- Official object: %s cells, %s patients.", format(nrow(cells), big.mark = ","), length(unique(cells$Patient))),
  sprintf("- Response groups: %s responders (mPR/PR), %s non-responders (NR).", sum(!duplicated(cells$Patient) & cells$response_group == "Responder"), sum(!duplicated(cells$Patient) & cells$response_group == "Non-responder")),
  "- Inferential unit is the patient. Cell-level values are summarized within patient, timepoint, and author-defined lineage.",
  "- Global cell-type proportions are descriptive because sorting strategies differ across libraries.",
  "",
  "## Strongest pretreatment associations",
  ""
)
for (i in seq_len(min(6, nrow(top_pre)))) {
  x <- top_pre[i, ]
  lines <- c(lines, sprintf("- `%s`: n=%s, response AUC=%s, Wilcoxon p=%s, FDR=%s.", x$metric, x$n_total, fmt(x$response_auc), fmt(x$wilcox_p), fmt(x$fdr)))
}
lines <- c(lines, "", "## Strongest post-treatment associations", "")
for (i in seq_len(min(6, nrow(top_post)))) {
  x <- top_post[i, ]
  lines <- c(lines, sprintf("- `%s`: n=%s, response AUC=%s, Wilcoxon p=%s, FDR=%s.", x$metric, x$n_total, fmt(x$response_auc), fmt(x$wilcox_p), fmt(x$fdr)))
}
lines <- c(lines, "", "## Strongest response-stratified changes", "")
for (i in seq_len(min(6, nrow(top_delta)))) {
  x <- top_delta[i, ]
  lines <- c(lines, sprintf("- `%s`: n=%s, response AUC=%s, Wilcoxon p=%s, FDR=%s.", x$metric, x$n_total, fmt(x$response_auc), fmt(x$wilcox_p), fmt(x$fdr)))
}
lines <- c(
  lines, "", "## Guardrails", "",
  "- These are fixed-signature and author-annotation analyses; no genes were selected from response labels.",
  "- Small lineage-specific patient counts can make AUCs unstable; every figure must show n and individual patients.",
  "- This reanalysis tests response associations but does not claim novelty for malignant IFN/MHC-II itself, which is the source paper's principal finding.",
  "- TCR metrics use the object-level CDR3 field and are affected by whether a patient/timepoint had a matched TCR-bearing library."
)
writeLines(lines, file.path(out_dir, "gse301741_seurat_response_summary.md"))

saveRDS(list(
  signature_coverage = coverage,
  patient_time = patient_time,
  pretreatment = pre,
  baseline_tests = baseline_tests,
  posttreatment = post,
  posttreatment_tests = post_tests,
  paired = wide,
  delta_tests = delta_tests
), file.path(out_dir, "gse301741_seurat_response_results.rds"), compress = "xz")

message("Completed GSE301741 response analysis: ", out_dir)
