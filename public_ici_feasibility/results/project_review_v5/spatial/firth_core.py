"""Small, validated Jeffreys-penalized binary logistic model with profile CIs."""

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit
from scipy.stats import chi2


def objective(beta, x, y):
    eta = x @ beta
    p = expit(eta)
    weight = p * (1 - p)
    information = x.T @ (weight[:, None] * x)
    sign, logdet = np.linalg.slogdet(information)
    if sign <= 0 or not np.isfinite(logdet):
        return np.inf, np.zeros(x.shape[1])
    ll = np.sum(y * eta - np.logaddexp(0, eta)) + .5 * logdet
    leverage = weight * np.sum(x * np.linalg.solve(information, x.T).T, axis=1)
    adjusted_score = x.T @ (y - p + leverage * (.5 - p))
    return -ll, -adjusted_score


def fit(x, y, fixed=None, start=None):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if np.linalg.matrix_rank(x) != x.shape[1]:
        raise ValueError("Rank-deficient Firth design")
    fixed = fixed or {}
    free = [j for j in range(x.shape[1]) if j not in fixed]
    beta = np.zeros(x.shape[1]) if start is None else np.array(start, float).copy()
    for j, value in fixed.items():
        beta[j] = value

    def reduced(v):
        b = beta.copy()
        b[free] = v
        value, gradient = objective(b, x, y)
        return value, gradient[free]

    opt = minimize(reduced, beta[free], jac=True, method="BFGS",
                   options={"gtol": 2e-9, "maxiter": 1000})
    beta[free] = opt.x
    val, grad = objective(beta, x, y)
    if not np.isfinite(val) or np.max(np.abs(grad[free])) > 2e-6:
        fallback = minimize(lambda v: reduced(v)[0], beta[free], method="Nelder-Mead",
                            options={"xatol": 1e-10, "fatol": 1e-11, "maxiter": 5000})
        opt = minimize(reduced, fallback.x, jac=True, method="BFGS",
                       options={"gtol": 2e-9, "maxiter": 1000})
        beta[free] = opt.x
        val, grad = objective(beta, x, y)
    if not np.isfinite(val) or np.max(np.abs(grad[free])) > 2e-6:
        raise RuntimeError(f"Firth fit did not converge: score={grad[free]}")
    return {"beta": beta, "loglik_penalized": -val,
            "max_abs_free_score": float(np.max(np.abs(grad[free]))),
            "n_iterations": int(opt.nit)}


def profile(x, y, fitted, j, level=.95):
    beta, ll = fitted["beta"], fitted["loglik_penalized"]
    target = chi2.ppf(level, 1)
    trace = []

    def lr(value):
        constrained = fit(x, y, fixed={j: value}, start=beta)
        statistic = max(0., 2 * (ll - constrained["loglik_penalized"]))
        trace.append({"coefficient": j, "value": float(value), "lr": statistic,
                      "max_abs_free_score": constrained["max_abs_free_score"]})
        return statistic

    bounds = []
    for direction in [-1, 1]:
        step = .5
        edge = beta[j] + direction * step
        for _ in range(22):
            if lr(edge) >= target:
                break
            step *= 1.7
            edge = beta[j] + direction * step
        else:
            raise RuntimeError("Could not bracket profile CI")
        bounds.append(brentq(lambda value: lr(value) - target,
                             min(edge, beta[j]), max(edge, beta[j]), xtol=1e-8))
    p = float(chi2.sf(lr(0), 1))
    return {"beta_ci_low": bounds[0], "beta_ci_high": bounds[1], "profile_p": p,
            "trace": trace, "lower_lr": lr(bounds[0]), "upper_lr": lr(bounds[1])}


def self_checks():
    checks = []
    for events, n in [(0, 12), (3, 19), (12, 12)]:
        x, y = np.ones((n, 1)), np.r_[np.ones(events), np.zeros(n-events)]
        beta = fit(x, y)["beta"][0]
        expected = np.log((events + .5) / (n - events + .5))
        checks.append({"check": f"intercept_{events}_of_{n}", "error": abs(beta-expected),
                       "passed": bool(abs(beta-expected) < 1e-6)})
    x = np.column_stack([np.ones(17), np.r_[np.zeros(8), np.ones(9)]])
    y = np.r_[np.zeros(8), np.ones(9)]
    b0 = np.log(.5 / 8.5)
    expected = np.array([b0, np.log(9.5/.5)-b0])
    b = fit(x, y)["beta"]
    checks.append({"check": "separated_two_group_closed_form", "error": float(np.max(abs(b-expected))),
                   "passed": bool(np.allclose(b, expected, atol=1e-6))})
    rng = np.random.default_rng(4781)
    x = np.column_stack([np.ones(30), rng.normal(size=(30, 2))])
    y = rng.binomial(1, .4, len(x))
    beta = np.array([-.2, .4, -.6])
    analytic = objective(beta, x, y)[1]
    numeric = np.array([(objective(beta + np.eye(3)[j]*1e-5, x, y)[0] -
                         objective(beta - np.eye(3)[j]*1e-5, x, y)[0]) / 2e-5 for j in range(3)])
    checks.append({"check": "penalized_gradient_finite_difference", "error": float(max(abs(analytic-numeric))),
                   "passed": bool(np.allclose(analytic, numeric, atol=1e-6))})
    assert all(c["passed"] for c in checks)
    return checks
