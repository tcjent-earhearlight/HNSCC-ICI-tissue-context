args <- commandArgs(trailingOnly = TRUE)
OUT <- normalizePath(args[[1]], mustWork = TRUE)
suppressPackageStartupMessages(library(survival))
d <- read.csv(file.path(OUT, "patient_scores_clinical.csv"), check.names = FALSE)
main <- read.csv(file.path(OUT, "cox_results.csv"), check.names = FALSE)
d$sex <- factor(d$sex, levels = c("Female", "Male"))
d$site4 <- factor(d$site4, levels = c("Oral cavity", "Oropharynx", "Larynx", "Hypopharynx"))
d$stage3 <- factor(d$stage3, levels = c("I-II", "III", "IV"))
d$smoking <- factor(d$smoking, levels = c("Never", "Ever"))
rows <- list(); ph_rows <- list(); validation <- list()

capture_fit <- function(expression) {
  notes <- character(0)
  value <- tryCatch(withCallingHandlers(expression, warning = function(w) {
    notes <<- c(notes, conditionMessage(w)); invokeRestart("muffleWarning")
  }), error = function(e) e)
  list(value = value, warnings = paste(unique(notes), collapse = " | "))
}

# Diagnostic response to the site-term PH flags; main models remain untouched.
for (score in c("AP", "CYT", "ECM", "Combo")) {
  data <- d
  data$score_z <- data[[paste0(score, "_z")]]
  data$time <- data$OS_time_days; data$event <- data$OS_event
  required <- c("score_z", "time", "event", "age10", "sex", "stage3", "site4", "smoking")
  sub <- droplevels(data[complete.cases(data[, required]) &
                         !is.na(data$time) & data$time > 0 & data$event %in% c(0, 1), ])
  original_id <- paste0("main__All_HNSC__OS__", score, "__clinical")
  original_cases <- read.csv(file.path(OUT, "validation", paste0(original_id, ".csv")))
  stopifnot(nrow(sub) == 493L, sum(sub$event) == 210L,
            !anyDuplicated(sub$patient_id), setequal(sub$patient_id, original_cases$patient_id))
  ref <- main[main$model_id == original_id, ]
  stopifnot(nrow(ref) == 1L, ref$n == nrow(sub), ref$events == sum(sub$event))
  model_id <- paste0("diagnostic__All_HNSC__OS__", score, "__clinical_site_stratified")
  formula <- Surv(time, event) ~ score_z + age10 + sex + stage3 + smoking + strata(site4)
  row <- data.frame(model_id = model_id, scope = "PH_diagnostic_sensitivity", cohort = "All HNSC",
    endpoint = "OS", score = score, adjustment = "clinical_site_stratified",
    formula = deparse(formula, width.cutoff = 500), n = nrow(sub), events = sum(sub$event),
    n_strata = nlevels(sub$site4), identical_main_patients = TRUE,
    n_parameters = NA_integer_, log_hr = NA_real_, se = NA_real_, hr = NA_real_,
    ci_low = NA_real_, ci_high = NA_real_, p = NA_real_, ph_score_p = NA_real_,
    ph_global_p = NA_real_, main_hr = ref$hr, main_ci_low = ref$ci_low,
    main_ci_high = ref$ci_high, main_p = ref$p, direction_matches_main = NA,
    status = "not_fitted", warnings = "", ph_status = "not_tested", ph_warnings = "", error = "")
  captured <- capture_fit(coxph(formula, data = sub, ties = "efron", x = TRUE, y = TRUE,
    singular.ok = FALSE, control = coxph.control(iter.max = 100)))
  fit <- captured$value; row$warnings <- captured$warnings
  if (inherits(fit, "error")) {
    row$status <- "failed"; row$error <- conditionMessage(fit)
  } else {
    beta <- coef(fit); se <- sqrt(diag(vcov(fit)))
    row$n_parameters <- length(beta)
    row$log_hr <- unname(beta["score_z"]); row$se <- unname(se["score_z"])
    row$hr <- exp(row$log_hr)
    row$ci_low <- exp(row$log_hr-qnorm(.975)*row$se)
    row$ci_high <- exp(row$log_hr+qnorm(.975)*row$se)
    row$p <- 2*pnorm(abs(row$log_hr/row$se), lower.tail = FALSE)
    row$direction_matches_main <- sign(row$log_hr) == sign(ref$log_hr)
    row$status <- if (all(is.finite(beta)) && all(is.finite(se)) &&
      !nzchar(row$warnings)) "ok" else "unstable"
    ph <- capture_fit(cox.zph(fit, transform = "km"))
    row$ph_warnings <- ph$warnings
    if (inherits(ph$value, "error")) {
      row$ph_status <- "failed"; row$ph_warnings <- paste(row$ph_warnings, conditionMessage(ph$value))
    } else {
      row$ph_status <- if (nzchar(row$ph_warnings)) "warning" else "ok"
      row$ph_score_p <- ph$value$table["score_z", "p"]
      row$ph_global_p <- ph$value$table["GLOBAL", "p"]
      ph_rows[[length(ph_rows)+1]] <- data.frame(model_id = model_id, score = score,
        term = rownames(ph$value$table), chisq = ph$value$table[, "chisq"],
        df = ph$value$table[, "df"], p = ph$value$table[, "p"], transform = "km")
    }
    filename <- paste0("validation/", model_id, ".csv")
    write.csv(data.frame(patient_id = sub$patient_id, time = sub$time, event = sub$event,
      site_stratum = sub$site4, fit$x, check.names = FALSE), file.path(OUT, filename), row.names = FALSE)
    validation[[length(validation)+1]] <- data.frame(model_id = model_id, family = "cox_stratified",
      path = filename, log_effect = row$log_hr, se = row$se, n = row$n, events = row$events)
  }
  rows[[length(rows)+1]] <- row
}
result <- do.call(rbind, rows)
result$q_bh_4 <- p.adjust(result$p, method = "BH")
write.csv(result, file.path(OUT, "cox_OS_site_stratified.csv"), row.names = FALSE, na = "")
if (length(ph_rows)) write.csv(do.call(rbind, ph_rows),
  file.path(OUT, "cox_OS_site_stratified_PH.csv"), row.names = FALSE, na = "")
if (length(validation)) write.csv(do.call(rbind, validation),
  file.path(OUT, "validation_site_stratified_manifest.csv"), row.names = FALSE, na = "")
print(result[, c("score", "n", "events", "hr", "ci_low", "ci_high", "p", "q_bh_4",
                 "ph_score_p", "ph_global_p", "status", "ph_status")])
stopifnot(nrow(result) == 4L, all(result$status == "ok"), all(result$ph_status == "ok"))
