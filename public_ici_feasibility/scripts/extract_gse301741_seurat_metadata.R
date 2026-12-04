#!/usr/bin/env Rscript

args <- commandArgs(trailingOnly = TRUE)
rds_path <- if (length(args) >= 1) args[[1]] else "public_ici_feasibility/data/GSE301741/GSE301741_Seurat_Object_QCpass_137020cells_withMetaData.rds"
out_dir <- if (length(args) >= 2) args[[2]] else "public_ici_feasibility/data/GSE301741"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
local_lib <- normalizePath("public_ici_feasibility/r_libs", mustWork = FALSE)
if (dir.exists(local_lib)) {
  .libPaths(c(local_lib, .libPaths()))
}

message("Reading: ", rds_path)
obj <- readRDS(rds_path)
message("Class: ", paste(class(obj), collapse = ", "))

md <- NULL
if (isS4(obj) && "meta.data" %in% slotNames(obj)) {
  md <- methods::slot(obj, "meta.data")
} else if (is.list(obj) && "meta.data" %in% names(obj)) {
  md <- obj[["meta.data"]]
}

if (is.null(md)) {
  stop("Could not find meta.data slot/list element.")
}

message("Metadata dimensions: ", paste(dim(md), collapse = " x "))
full_out <- file.path(out_dir, "gse301741_seurat_metadata_full.csv")
cols_out <- file.path(out_dir, "gse301741_seurat_metadata_columns.txt")
write.csv(md, full_out, row.names = TRUE)
writeLines(colnames(md), cols_out)

keywords <- "response|responder|pTR|path|regression|clinical|outcome|time|pre|post|patient|sample|tumou?r|site|condition|treat|therapy|PD|ICI|clone|TCR"
hit_cols <- grep(keywords, colnames(md), ignore.case = TRUE, value = TRUE)
if (length(hit_cols) == 0) {
  hit_cols <- colnames(md)[seq_len(min(25, ncol(md)))]
}
slim <- md[, unique(hit_cols), drop = FALSE]
slim_out <- file.path(out_dir, "gse301741_seurat_metadata_key_columns.csv")
write.csv(slim, slim_out, row.names = TRUE)

summary_out <- file.path(out_dir, "gse301741_seurat_metadata_summary.txt")
con <- file(summary_out, open = "wt")
on.exit(close(con), add = TRUE)
writeLines(c(
  paste("class:", paste(class(obj), collapse = ", ")),
  paste("metadata_n_rows:", nrow(md)),
  paste("metadata_n_cols:", ncol(md)),
  "matched_columns:",
  hit_cols
), con)
for (cc in hit_cols) {
  x <- md[[cc]]
  vals <- sort(unique(as.character(x)))
  vals <- vals[!is.na(vals)]
  writeLines(c("", paste0("[", cc, "] n_unique=", length(vals))), con)
  writeLines(utils::head(vals, 50), con)
}

message("Wrote: ", full_out)
message("Wrote: ", slim_out)
message("Wrote: ", summary_out)
