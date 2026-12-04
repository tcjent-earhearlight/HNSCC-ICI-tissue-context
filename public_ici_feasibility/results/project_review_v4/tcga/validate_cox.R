args <- commandArgs(trailingOnly = TRUE)
out <- normalizePath(args[[1]], mustWork = TRUE)
suppressPackageStartupMessages(library(survival))
d <- read.csv(file.path(out, "patient_scores.csv"), check.names = FALSE)
scores <- c("AP_original", "CYT_original", "AP_no_shared", "CYT_no_shared")
rows <- list()
residual_rows <- list()
for (cohort in c("All HNSC", "Larynx")) {
  s <- if (cohort == "Larynx") d[d$site == "Larynx", ] else d
  s <- s[!is.na(s$OS_time_days) & s$OS_time_days > 0 & s$OS_event %in% c(0, 1), ]
  for (score in scores) {
    s$score_z <- as.numeric(scale(s[[score]]))
    fit <- coxph(Surv(OS_time_days, OS_event) ~ score_z, data = s,
                 ties = "efron", x = TRUE, y = TRUE)
    ph <- cox.zph(fit, transform = "km")
    beta <- unname(coef(fit)[[1]])
    se <- sqrt(vcov(fit)[1, 1])
    rows[[length(rows) + 1]] <- data.frame(
      cohort = cohort, score = score, r_log_hr = beta, r_se_log_hr = se,
      ph_score_chisq = ph$table["score_z", "chisq"],
      ph_score_p = ph$table["score_z", "p"],
      r_version = R.version.string, survival_version = as.character(packageVersion("survival"))
    )
    residual_rows[[length(residual_rows) + 1]] <- data.frame(
      cohort = cohort, score = score, time_days = ph$time,
      km_transformed_time = ph$x, scaled_schoenfeld = ph$y[, 1]
    )
  }
}
write.csv(do.call(rbind, rows), file.path(out, "cox_independent_validation.csv"), row.names = FALSE)
write.csv(do.call(rbind, residual_rows), file.path(out, "cox_ph_residual_source.csv"), row.names = FALSE)
cat("Independent Cox estimates and PH score tests written.\n")
