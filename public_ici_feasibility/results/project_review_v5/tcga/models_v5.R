args <- commandArgs(trailingOnly = TRUE)
OUT <- normalizePath(args[[1]], mustWork = TRUE)
suppressPackageStartupMessages(library(survival))
d <- read.csv(file.path(OUT, "patient_scores_clinical.csv"), check.names = FALSE)
primary <- c("AP", "CYT", "ECM", "Combo")
d$sex <- factor(d$sex, levels = c("Female", "Male"))
d$site4 <- factor(d$site4, levels = c("Oral cavity", "Oropharynx", "Larynx", "Hypopharynx"))
d$stage3 <- factor(d$stage3, levels = c("I-II", "III", "IV"))
d$stage2 <- factor(d$stage2, levels = c("I-II", "III-IV"))
d$T4 <- factor(d$T4, levels = c("T1", "T2", "T3", "T4"))
d$smoking <- factor(d$smoking, levels = c("Never", "Ever"))
cox_rows <- list(); ph_rows <- list(); node_rows <- list(); all_terms <- list()
validation <- list(); interaction_rows <- list(); conditional_rows <- list()
dir.create(file.path(OUT, "validation"), showWarnings = FALSE)

save_table <- function(rows, filename) {
  if (length(rows)) write.csv(do.call(rbind, rows), file.path(OUT, filename), row.names = FALSE, na = "")
}
id <- function(...) gsub("[^A-Za-z0-9_-]", "_", paste(..., sep = "__"))
covariates <- function(data, node = FALSE) {
  terms <- c("age10", "sex", if (node) "T4" else "stage3", "site4", "smoking")
  terms[vapply(terms, function(k) length(unique(na.omit(data[[k]]))) > 1, logical(1))]
}
capture_fit <- function(expression) {
  notes <- character(0)
  value <- tryCatch(withCallingHandlers(expression, warning = function(w) {
    notes <<- c(notes, conditionMessage(w)); invokeRestart("muffleWarning")
  }), error = function(e) e)
  list(value = value, warnings = paste(unique(notes), collapse = " | "))
}

fit_cox <- function(data, cohort, endpoint, score, adjustment, scope, assay = NULL) {
  data$score_z <- data[[paste0(score, "_z")]]
  data$time <- data[[paste0(endpoint, "_time_days")]]
  data$event <- data[[paste0(endpoint, "_event")]]
  clinical <- covariates(data)
  vars <- character(0)
  if (adjustment %in% c("clinical", "clinical_ptprc", "clinical_hpv")) vars <- clinical
  if (adjustment == "clinical_ptprc") vars <- c(vars, "PTPRC_z")
  if (!is.null(assay)) data$hpv <- data[[assay]]
  if (adjustment == "clinical_hpv") vars <- c(vars, "hpv")
  if (adjustment == "age_sex_hpv") vars <- c("age10", "sex", "hpv")
  required <- unique(c("score_z", "time", "event", vars,
                       if (adjustment == "unadjusted_cc") clinical else character(0)))
  sub <- droplevels(data[complete.cases(data[, required, drop = FALSE]) &
                         !is.na(data$time) & data$time > 0 & data$event %in% c(0, 1), ])
  model_id <- id(scope, cohort, endpoint, score, adjustment)
  rhs <- paste(c("score_z", vars), collapse = " + ")
  formula <- as.formula(paste("Surv(time, event) ~", rhs))
  row <- data.frame(model_id = model_id, scope = scope, cohort = cohort, endpoint = endpoint,
    score = score, adjustment = adjustment, formula = deparse(formula, width.cutoff = 500),
    cohort_n = nrow(data), n = nrow(sub), events = sum(sub$event), excluded_n = nrow(data)-nrow(sub),
    n_parameters = NA_integer_, events_per_parameter = NA_real_,
    log_hr = NA_real_, se = NA_real_, hr = NA_real_, ci_low = NA_real_, ci_high = NA_real_, p = NA_real_,
    ph_score_p = NA_real_, ph_global_p = NA_real_, status = "not_fitted", warnings = "", error = "",
    stringsAsFactors = FALSE)
  if (nrow(sub) < 20 || sum(sub$event) < 8) {
    row$status <- "insufficient_information"; row$error <- "Fewer than 20 complete patients or 8 events"
    cox_rows[[length(cox_rows)+1]] <<- row; return(NULL)
  }
  fitted <- capture_fit(coxph(formula, data = sub, ties = "efron", x = TRUE, y = TRUE,
                            singular.ok = FALSE, control = coxph.control(iter.max = 100)))
  row$warnings <- fitted$warnings
  fit <- fitted$value
  if (inherits(fit, "error")) {
    row$status <- "failed"; row$error <- conditionMessage(fit)
  } else {
    beta <- coef(fit); se <- sqrt(diag(vcov(fit)))
    row$n_parameters <- length(beta); row$events_per_parameter <- row$events/length(beta)
    row$log_hr <- unname(beta["score_z"]); row$se <- unname(se["score_z"])
    row$hr <- exp(row$log_hr); row$ci_low <- exp(row$log_hr-1.95996398454*row$se)
    row$ci_high <- exp(row$log_hr+1.95996398454*row$se)
    row$p <- 2*pnorm(abs(row$log_hr/row$se), lower.tail = FALSE)
    row$status <- if (all(is.finite(beta)) && all(is.finite(se)) &&
                     !grepl("infinite|converg|singular", row$warnings, ignore.case = TRUE)) "ok" else "unstable"
    if (row$status == "ok" && row$events_per_parameter < 5) row$status <- "low_information"
    ph <- capture_fit(cox.zph(fit, transform = "km"))
    if (inherits(ph$value, "error")) {
      row$warnings <- paste(row$warnings, "PH test failed:", conditionMessage(ph$value))
    } else {
      row$ph_score_p <- ph$value$table["score_z", "p"]
      row$ph_global_p <- ph$value$table["GLOBAL", "p"]
      ph_rows[[length(ph_rows)+1]] <<- data.frame(model_id = model_id, term = rownames(ph$value$table),
         chisq = ph$value$table[, "chisq"], df = ph$value$table[, "df"], p = ph$value$table[, "p"],
         transform = "km", stringsAsFactors = FALSE)
    }
    all_terms[[length(all_terms)+1]] <<- data.frame(model_id = model_id, term = names(beta),
          beta = unname(beta), se = unname(se), p = 2*pnorm(abs(beta/se), lower.tail = FALSE),
          stringsAsFactors = FALSE)
    if (scope == "main" && cohort == "All HNSC" && endpoint == "OS" &&
        adjustment %in% c("unadjusted", "clinical")) {
      design <- data.frame(patient_id = sub$patient_id, time = sub$time, event = sub$event,
                           fit$x, check.names = FALSE)
      filename <- paste0("validation/", model_id, ".csv")
      write.csv(design, file.path(OUT, filename), row.names = FALSE)
      validation[[length(validation)+1]] <<- data.frame(model_id = model_id, family = "cox",
            path = filename, log_effect = row$log_hr, se = row$se, n = row$n, events = row$events)
    }
  }
  cox_rows[[length(cox_rows)+1]] <<- row
  if (inherits(fit, "error")) return(NULL)
  invisible(fit)
}

fit_node <- function(data, score, adjustment, scope = "main", assay = NULL) {
  data$score_z <- data[[paste0(score, "_z")]]
  clinical <- covariates(data, node = TRUE)
  vars <- if (adjustment %in% c("clinical", "clinical_ptprc", "clinical_hpv")) clinical else character(0)
  if (adjustment == "clinical_ptprc") vars <- c(vars, "PTPRC_z")
  if (adjustment == "clinical_hpv") {
    data$hpv <- data[[assay]]
    vars <- c(vars, "hpv")
  }
  required <- c("node_positive", "score_z", vars,
                if (adjustment == "unadjusted_cc") clinical else character(0))
  sub <- droplevels(data[complete.cases(data[, required, drop = FALSE]), ])
  formula <- as.formula(paste("node_positive ~", paste(c("score_z", vars), collapse = " + ")))
  stopifnot(!grepl("stage", deparse(formula)))
  model_id <- id("node", scope, score, adjustment)
  row <- data.frame(model_id = model_id, scope = scope, score = score, adjustment = adjustment,
       formula = deparse(formula, width.cutoff = 500), n = nrow(sub), node_positive_n = sum(sub$node_positive),
       node_negative_n = sum(sub$node_positive == 0), excluded_n = nrow(data)-nrow(sub),
       n_parameters = NA_integer_, log_or = NA_real_, se = NA_real_, odds_ratio = NA_real_,
       ci_low = NA_real_, ci_high = NA_real_, p = NA_real_, status = "not_fitted", warnings = "", error = "")
  captured <- capture_fit(glm(formula, data = sub, family = binomial(), control = glm.control(maxit = 100)))
  fit <- captured$value; row$warnings <- captured$warnings
  if (inherits(fit, "error")) {
    row$status <- "failed"; row$error <- conditionMessage(fit)
  } else {
    table <- coef(summary(fit)); row$n_parameters <- nrow(table)
    row$log_or <- table["score_z", "Estimate"]; row$se <- table["score_z", "Std. Error"]
    row$p <- table["score_z", "Pr(>|z|)"]; row$odds_ratio <- exp(row$log_or)
    row$ci_low <- exp(row$log_or-1.95996398454*row$se); row$ci_high <- exp(row$log_or+1.95996398454*row$se)
    row$status <- if (fit$converged && all(is.finite(coef(fit))) && max(abs(coef(fit))) < 20 &&
                     !grepl("0 or 1|converg", row$warnings)) "ok" else "unstable"
    separated <- character(0)
    for (v in vars) if (is.factor(sub[[v]])) {
      tab <- table(sub[[v]], factor(sub$node_positive, levels = c(0, 1)))
      levels_separated <- rownames(tab)[rowSums(tab) > 0 & apply(tab, 1, min) == 0]
      if (length(levels_separated)) separated <- c(separated, paste(v, levels_separated, sep = ":"))
    }
    if (length(separated)) {
      row$status <- "unstable"
      row$warnings <- paste(row$warnings, "Pure-outcome factor levels:", paste(separated, collapse = ";"))
    }
    if (scope == "main" && adjustment == "clinical") {
      filename <- paste0("validation/", model_id, ".csv")
      design <- data.frame(patient_id = sub$patient_id, event = sub$node_positive,
                           model.matrix(fit), check.names = FALSE)
      write.csv(design, file.path(OUT, filename), row.names = FALSE)
      validation[[length(validation)+1]] <<- data.frame(model_id = model_id, family = "logistic",
          path = filename, log_effect = row$log_or, se = row$se, n = row$n, events = row$node_positive_n)
    }
  }
  node_rows[[length(node_rows)+1]] <<- row
}

# Main and nested larynx analyses are fixed before viewing their associations.
for (cohort in c("All HNSC", "Larynx")) {
  sub <- if (cohort == "Larynx") d[d$site4 == "Larynx", ] else d
  for (ep in c("OS", "PFI", "DSS")) for (score in primary)
    for (adjustment in c("unadjusted", "unadjusted_cc", "clinical"))
      fit_cox(sub, cohort, ep, score, adjustment, "main")
}
save_table(cox_rows, "cox_results.csv")
cat("Main Cox estimates written.\n")
print(subset(do.call(rbind, cox_rows), cohort == "All HNSC" & endpoint == "OS" & adjustment == "clinical",
             select = c(score, n, events, hr, ci_low, ci_high, p)))

for (score in c("AP", "CYT", "ECM")) for (adj in c("unadjusted", "unadjusted_cc", "clinical"))
  fit_node(d, score, adj)
save_table(node_rows, "node_logistic.csv")
cat("Main clinical-node estimates written.\n")

# Bounded, fixed composition and legacy-combo sensitivities: OS only.
for (score in primary) fit_cox(d, "All HNSC", "OS", score, "clinical_ptprc", "composition")
for (score in c("AP_no_shared", "CYT_no_shared", "AP_common", "CYT_common", "ECM_common", "Combo_common"))
  for (adj in c("clinical", "clinical_ptprc")) fit_cox(d, "All HNSC", "OS", score, adj, "composition")
for (adj in c("unadjusted", "unadjusted_cc", "clinical"))
  fit_cox(d, "All HNSC", "OS", "Combo_legacy", adj, "legacy_combo")
for (score in c("AP", "CYT", "ECM")) fit_node(d, score, "clinical_ptprc", "composition")
for (score in c("AP_no_shared", "CYT_no_shared", "AP_common", "CYT_common", "ECM_common"))
  fit_node(d, score, "clinical", "composition")

# Requested confound check: fixed RNA-known subset, T not total stage, same cases in both fits.
rna <- d[!is.na(d$molecular_binary), ]
for (score in c("AP", "CYT", "ECM")) for (adj in c("clinical", "clinical_hpv"))
  fit_node(rna, score, adj, "RNA_known_subset", assay = "molecular_binary")

# Conditional likelihood removes site intercepts; pure-outcome sites contain no within-site information.
for (score in c("AP", "CYT", "ECM")) for (with_hpv in c(FALSE, TRUE)) {
  sub <- rna; sub$score_z <- sub[[paste0(score, "_z")]]; sub$hpv <- sub$molecular_binary
  vars <- c("score_z", "age10", "sex", "T4", "smoking", "site4", "node_positive", "hpv")
  sub <- droplevels(sub[complete.cases(sub[, vars]), ])
  n_complete <- nrow(sub); positive_complete <- sum(sub$node_positive)
  mixed <- names(which(tapply(sub$node_positive, sub$site4, function(x) length(unique(x))) == 2))
  sub <- droplevels(sub[sub$site4 %in% mixed, ])
  rhs <- c("score_z", "age10", "sex", "T4", "smoking", if (with_hpv) "hpv", "strata(site4)")
  formula <- as.formula(paste("node_positive ~", paste(rhs, collapse = " + ")))
  captured <- capture_fit(clogit(formula, data = sub, method = "exact", control = coxph.control(iter.max = 100)))
  fit <- captured$value
  row <- data.frame(score = score, adjustment = if (with_hpv) "clinical_RNA_HPV_site_conditional" else "clinical_site_conditional",
       formula = deparse(formula, width.cutoff = 500), known_RNA_n = nrow(rna), complete_n = n_complete,
       complete_positive_n = positive_complete, informative_n = nrow(sub), informative_positive_n = sum(sub$node_positive),
       noninformative_excluded_n = n_complete-nrow(sub), n_sites_informative = nlevels(sub$site4),
       odds_ratio = NA_real_, ci_low = NA_real_, ci_high = NA_real_, p = NA_real_,
       status = "ok", warnings = captured$warnings, error = "")
  if (inherits(fit, "error")) {
    row$status <- "failed"; row$error <- conditionMessage(fit)
  } else {
    beta <- unname(coef(fit)["score_z"]); se <- sqrt(vcov(fit)["score_z", "score_z"])
    row$odds_ratio <- exp(beta); row$ci_low <- exp(beta-1.95996398454*se); row$ci_high <- exp(beta+1.95996398454*se)
    row$p <- 2*pnorm(abs(beta/se), lower.tail = FALSE)
    if (nzchar(captured$warnings) || !is.finite(se)) row$status <- "unstable"
  }
  conditional_rows[[length(conditional_rows)+1]] <- row
}

# Keep assay populations distinct; the limited model avoids claiming full clinical control.
for (assay in c("p16_binary", "ish_binary", "molecular_binary")) {
  sub <- d[!is.na(d[[assay]]), ]
  if (!nrow(sub)) next
  for (score in primary) for (adj in c("unadjusted", "age_sex_hpv", "clinical", "clinical_hpv"))
    fit_cox(sub, assay, "OS", score, adj, "hpv_known_subset", assay = assay)
}

# Site-specific OS estimates are context. Heterogeneity is tested jointly, not by comparing p-values.
for (site in levels(d$site4)) for (score in primary)
  fit_cox(d[d$site4 == site, ], site, "OS", score, "unadjusted", "site_context")
for (score in primary) {
  data <- d; data$score_z <- data[[paste0(score, "_z")]]
  data$time <- data$OS_time_days; data$event <- data$OS_event
  sub <- droplevels(data[complete.cases(data[, c("time", "event", "score_z", "age10", "sex", "stage3", "site4", "smoking")]) &
                         !is.na(data$time) & data$time > 0, ])
  formula0 <- Surv(time, event) ~ score_z + age10 + sex + stage3 + site4 + smoking
  formula1 <- Surv(time, event) ~ score_z * site4 + age10 + sex + stage3 + smoking
  fit0 <- capture_fit(coxph(formula0, data = sub, ties = "efron", singular.ok = FALSE))
  fit1 <- capture_fit(coxph(formula1, data = sub, ties = "efron", singular.ok = FALSE))
  row <- data.frame(score = score, n = nrow(sub), events = sum(sub$event), df = 3,
                    lr_chisq = NA_real_, p = NA_real_, status = "ok", warnings = "")
  row$warnings <- paste(fit0$warnings, fit1$warnings)
  if (inherits(fit0$value, "error") || inherits(fit1$value, "error")) {
    row$status <- "failed"
  } else if (grepl("infinite|converg|singular", row$warnings, ignore.case = TRUE)) {
    row$status <- "unstable"
  } else {
    row$lr_chisq <- 2*(fit1$value$loglik[2]-fit0$value$loglik[2])
    row$df <- length(coef(fit1$value))-length(coef(fit0$value))
    row$p <- pchisq(row$lr_chisq, df = row$df, lower.tail = FALSE)
  }
  interaction_rows[[length(interaction_rows)+1]] <- row
}

cox <- do.call(rbind, cox_rows)
cox$q_family <- NA_real_
for (group in unique(paste(cox$scope, cox$cohort, cox$endpoint, cox$adjustment))) {
  ii <- paste(cox$scope, cox$cohort, cox$endpoint, cox$adjustment) == group
  cox$q_family[ii] <- p.adjust(cox$p[ii], method = "BH")
}
node <- do.call(rbind, node_rows)
node$q_family <- NA_real_
for (group in unique(paste(node$scope, node$adjustment))) {
  ii <- paste(node$scope, node$adjustment) == group
  node$q_family[ii] <- p.adjust(node$p[ii], method = "BH")
}
interactions <- do.call(rbind, interaction_rows)
interactions$q_bh_4 <- p.adjust(interactions$p, method = "BH")
write.csv(cox, file.path(OUT, "cox_results.csv"), row.names = FALSE, na = "")
write.csv(node, file.path(OUT, "node_logistic.csv"), row.names = FALSE, na = "")
write.csv(interactions, file.path(OUT, "site_interaction_tests.csv"), row.names = FALSE, na = "")
save_table(ph_rows, "cox_PH_checks.csv")
save_table(all_terms, "cox_all_coefficients.csv")
save_table(validation, "validation_manifest.csv")
conditional <- do.call(rbind, conditional_rows)
conditional$q_bh_3 <- ave(conditional$p, conditional$adjustment, FUN = function(p) p.adjust(p, "BH"))
write.csv(conditional, file.path(OUT, "node_RNA_HPV_conditional_sensitivity.csv"), row.names = FALSE, na = "")
failures <- subset(cox, status != "ok" | nzchar(warnings) | nzchar(error))
write.csv(failures, file.path(OUT, "cox_model_warnings.csv"), row.names = FALSE, na = "")
write.csv(subset(node, status != "ok" | nzchar(warnings) | nzchar(error)),
          file.path(OUT, "node_model_warnings.csv"), row.names = FALSE, na = "")
writeLines(c(R.version.string, paste("survival", packageVersion("survival"))), file.path(OUT, "R_versions.txt"))
cat("All fixed models completed. Cox:", nrow(cox), "; node:", nrow(node), "\n")
print(table(cox$status))
