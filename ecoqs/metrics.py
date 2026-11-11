"""Absolute held-out prediction metrics for count models (complements log-likelihood gains).

All metrics are computed on out-of-fold predictions: each row's predicted mean comes from the NB
model fitted on the other folds, with covariates standardized on the training folds only (as in
``exp_ab_select.score``).

* ``D2``: deviance explained, ``1 - dev(model) / dev(null)``, Poisson deviance of the predicted
  means; the null predicts the training-fold mean count for every held-out row. An R^2 for counts:
  0 = no better than a constant, 1 = perfect. It includes what effort alone explains, so compare
  against the ``effort only`` row.
* ``rho``: Spearman rank correlation between predicted and observed count per run (does the model
  rank routes by abundance?). Effort is divided out on both sides.
* ``AUC``: area under the ROC curve for detection (count > 0) scored by the predicted
  ``P(count > 0) = 1 - (1 + alpha mu)^(-1/alpha)``. 0.5 = chance, 1 = perfect separation.
"""

import numpy as np
from scipy.stats import rankdata, spearmanr

from ecoqs.validation import fit_nb


def heldout_predictions(effort: np.ndarray, y: np.ndarray, x: np.ndarray | None, labels: np.ndarray):
    """Out-of-fold predicted means, NB alphas, and null (training-mean) predictions."""
    x_all = effort if x is None else np.hstack([effort, x])
    mu, alpha, null = np.empty(len(y)), np.empty(len(y)), np.empty(len(y))
    for f in np.unique(labels):
        tr, te = labels != f, labels == f
        mean, sd = x_all[tr].mean(0), x_all[tr].std(0)
        sd = np.where(sd > 0, sd, 1.0)
        design = np.hstack([np.ones((len(x_all), 1)), (x_all - mean) / sd])
        fit = fit_nb(design[tr], y[tr])
        mu[te] = np.exp(design[te] @ fit.coef)
        alpha[te] = fit.alpha
        null[te] = y[tr].mean()
    return mu, alpha, null


def nb_logpmf(y: np.ndarray, mu: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Per-row NB2 log-pmf (mean ``mu``, variance ``mu + alpha mu^2``)."""
    from scipy.special import gammaln
    r = 1.0 / alpha
    mu = np.maximum(mu, 1e-300)
    return (gammaln(y + r) - gammaln(r) - gammaln(y + 1) + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu)))


def row_metrics(y, mu, alpha, null, runs, idx=None) -> dict[str, float]:
    """Metrics of fixed out-of-fold predictions on rows ``idx`` (all rows if None); for bootstraps."""
    if idx is not None:
        y, mu, alpha, null, runs = y[idx], mu[idx], alpha[idx], null[idx], runs[idx]
    p_det = 1 - (1 + alpha * mu) ** (-1 / alpha)
    return {"LL": float(nb_logpmf(y, mu, alpha).sum()),
            "D2": 1 - poisson_deviance(y, mu) / poisson_deviance(y, null),
            "rho": float(spearmanr(mu / runs, y / runs)[0]),
            "AUC": auroc(y > 0, p_det)}


def poisson_deviance(y: np.ndarray, mu: np.ndarray) -> float:
    mu = np.maximum(mu, 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(y > 0, y * np.log(y / mu), 0.0)
    return float(2 * np.sum(t - (y - mu)))


def auroc(labels: np.ndarray, score: np.ndarray) -> float:
    pos = labels.astype(bool)
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def metrics(effort: np.ndarray, y: np.ndarray, x: np.ndarray | None, labels: np.ndarray,
            runs: np.ndarray) -> dict[str, float]:
    """D2, Spearman rho (per run) and detection AUROC of out-of-fold predictions."""
    mu, alpha, null = heldout_predictions(effort, y, x, labels)
    p_det = 1 - (1 + alpha * mu) ** (-1 / alpha)
    return {"D2": 1 - poisson_deviance(y, mu) / poisson_deviance(y, null),
            "rho": float(spearmanr(mu / runs, y / runs)[0]),
            "AUC": auroc(y > 0, p_det)}
