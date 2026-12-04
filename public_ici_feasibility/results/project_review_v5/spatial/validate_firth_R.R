#!/usr/bin/env Rscript
# Independent numerical Firth/profile check using only base R, no Python code.
args <- commandArgs(trailingOnly = TRUE)
out <- normalizePath(args[[1]])
d <- read.csv(file.path(out, "patient_source.csv"), check.names = FALSE)
terms <- c("cyto_mean", "cyto_contrast")
X <- cbind(1, scale(as.matrix(d[, terms]), center = TRUE, scale = TRUE))
nll <- function(beta, y) {
  eta <- drop(X %*% beta)
  p <- plogis(eta)
  W <- p * (1 - p)
  I <- crossprod(X, X * W)
  detI <- determinant(I, logarithm = TRUE)
  if (detI$sign <= 0 || !is.finite(detI$modulus[[1]])) return(1e50)
  log1pexp <- pmax(eta, 0) + log1p(exp(-abs(eta)))
  -sum(y * eta - log1pexp) - 0.5 * detI$modulus[[1]]
}
rows <- list()
for (endpoint in c("ORR", "DCR")) {
  y <- d[[endpoint]]
  fitted <- optim(rep(0, ncol(X)), nll, y = y, method = "BFGS",
                  control = list(reltol = 1e-12, maxit = 3000))
  stopifnot(fitted$convergence == 0)
  beta <- fitted$par
  for (j in 2:3) {
    constrained <- function(value) {
      objective <- function(free) {
        b <- beta
        b[j] <- value
        b[-j] <- free
        nll(b, y)
      }
      fit0 <- optim(beta[-j], objective, method = "BFGS",
                    control = list(reltol = 1e-12, maxit = 3000))
      stopifnot(fit0$convergence == 0)
      fit0$value
    }
    lr <- function(value) max(0, 2 * (constrained(value) - fitted$value))
    bounds <- c()
    for (direction in c(-1, 1)) {
      step <- 0.5
      edge <- beta[j] + direction * step
      while (lr(edge) < qchisq(0.95, 1)) {
        step <- step * 1.7
        stopifnot(step < 1000)
        edge <- beta[j] + direction * step
      }
      bound <- uniroot(function(value) lr(value) - qchisq(0.95, 1),
                       sort(c(edge, beta[j])), tol = 1e-8)$root
      bounds <- c(bounds, bound)
    }
    rows[[length(rows) + 1]] <- data.frame(
      endpoint = endpoint, term = terms[j-1], beta_R = beta[j],
      OR_R = exp(beta[j]), beta_ci_low_R = bounds[1], beta_ci_high_R = bounds[2],
      profile_p_R = pchisq(lr(0), df = 1, lower.tail = FALSE),
      loglik_penalized_R = -fitted$value, convergence = fitted$convergence)
  }
}
result <- do.call(rbind, rows)
write.csv(result, file.path(out, "firth_independent_R.csv"), row.names = FALSE)
print(result, digits = 9)
