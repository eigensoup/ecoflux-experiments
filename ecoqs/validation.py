"""eBird validation models of the EcoScape paper (Supplement S2), rebuilt with scipy.

Per species, grid cells of 0.01 degrees from all states are pooled. A cell is kept if it has at
least 10 checklists and at least one habitat pixel among the 3 x 3 pixels under it. The
response is the summed count of the species, modelled by a negative-binomial GLM (NB2, log
link) with log-transformed effort covariates (number of checklists, average distance, average
duration) and an optional connectivity covariate. All covariates are scaled to mean 0 and
standard deviation 1, and models are ranked by AIC.
"""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln

# Default EcoScape output: dispersal distance d, half-Cauchy dispersal, with permeability.
ECOSCAPE_DIR = "Cv4_distance:1_scale_permeability:1_cauchy:True_permeability:True_num_simulations:1000"
SPECIES = ("acowoo", "pilwoo", "stejay")


@dataclass
class Cells:
    """Pooled grid cells of one species."""

    square: list[str]
    state: list[str]
    counts: np.ndarray
    effort: np.ndarray
    """Columns: log checklists, log average km, log average minutes (unscaled)."""
    covariates: dict[str, np.ndarray]
    """Named candidate covariates, unscaled."""
    lat: np.ndarray
    lng: np.ndarray


def read_csv(path: Path) -> dict[str, dict[str, str]]:
    """Read an observations CSV keyed by grid square."""
    with path.open() as f:
        return {row["Square"]: row for row in csv.DictReader(f)}


def load_species(root: Path, species: str, min_checklists: int = 10,
                 derived: Path | None = None, arm_b_files: tuple[str, ...] = ()) -> Cells:
    """Pool the per-state observation tables of a species.

    If ``derived`` is given, each file name in ``arm_b_files`` is read from
    ``derived/<species>/<state>/`` and its columns are added as covariates named
    ``<file stem>:<column>``. Cells missing from a derived table are dropped.
    """
    squares: list[str] = []
    states: list[str] = []
    counts: list[float] = []
    effort: list[list[float]] = []
    cov: dict[str, list[float]] = {"ecoscape": [], "omniscape": [], "omniscape_hab": [],
                                   "log_patch": []}
    lat: list[float] = []
    lng: list[float] = []
    for state_dir in sorted((root / species).glob("US-*")):
        out = state_dir / "Output"
        eco = read_csv(out / ECOSCAPE_DIR / "observations.csv")
        patch = read_csv(out / ECOSCAPE_DIR / "observations-patchsize.csv")
        omni = read_csv(out / "omniscape" / "observations-omniscape.csv")
        extra = {}
        if derived is not None:
            for name in arm_b_files:
                extra[Path(name).stem] = read_csv(derived / species / state_dir.name / name)
        for key, row in eco.items():
            n = int(row["NumChecklists"])
            if n < min_checklists or float(row["max_hab"]) <= 0 or key not in omni:
                continue
            if any(key not in table for table in extra.values()):
                continue
            for stem, table in extra.items():
                for column, value in table[key].items():
                    if column != "Square":
                        cov.setdefault(f"{stem}:{column}", []).append(float(value))
            squares.append(key)
            states.append(state_dir.name)
            counts.append(float(row["NumBirds"]))
            # Stationary checklists have distance 0; a small offset keeps the log finite.
            effort.append([np.log(n), np.log(float(row["TotalKm"]) / n + 0.01),
                           np.log(float(row["TotalMinutes"]) / n)])
            cov["ecoscape"].append(float(row["avg_repop"]))
            cov["omniscape"].append(float(omni[key]["avg_repop"]))
            cov["omniscape_hab"].append(float(omni[key]["avg_repop_in_hab"]))
            cov["log_patch"].append(np.log(float(patch[key]["avg_repop"]) + 1e-6))
            lat.append(float(row["lat"]))
            lng.append(float(row["lng"]))
    return Cells(square=squares, state=states, counts=np.array(counts),
                 effort=np.array(effort),
                 covariates={k: np.array(v) for k, v in cov.items()},
                 lat=np.array(lat), lng=np.array(lng))


def standardize(x: np.ndarray) -> np.ndarray:
    """Scale columns to mean 0 and standard deviation 1."""
    sd = x.std(0)
    return (x - x.mean(0)) / np.where(sd > 0, sd, 1.0)


@dataclass
class Fit:
    """A fitted negative-binomial GLM."""

    coef: np.ndarray
    se: np.ndarray
    alpha: float
    loglik: float
    k: int
    """Number of parameters, including the dispersion."""

    @property
    def aic(self) -> float:
        """Akaike information criterion."""
        return 2 * self.k - 2 * self.loglik


def nb_loglik(params: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
    """NB2 log-likelihood with log link; the last parameter is log alpha."""
    beta, log_alpha = params[:-1], params[-1]
    r = np.exp(-log_alpha)
    eta = x @ beta
    log_mu = eta
    # log NB pmf: lgamma(y + r) - lgamma(r) - lgamma(y + 1) + r log(r / (r + mu)) + y log(mu / (r + mu))
    log_r_mu = np.logaddexp(np.log(r), log_mu)
    return float(np.sum(gammaln(y + r) - gammaln(r) - gammaln(y + 1)
                        + r * (np.log(r) - log_r_mu) + y * (log_mu - log_r_mu)))


def fit_nb(x: np.ndarray, y: np.ndarray) -> Fit:
    """Fit an NB2 GLM by maximum likelihood; ``x`` includes the intercept column."""
    start = np.zeros(x.shape[1] + 1)
    start[0] = np.log(y.mean() + 0.1)
    res = minimize(lambda t: -nb_loglik(t, x, y), start, method="BFGS",
                   options={"maxiter": 2000, "gtol": 1e-7})
    cov = res.hess_inv if isinstance(res.hess_inv, np.ndarray) else np.eye(len(start))
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    return Fit(coef=res.x[:-1], se=se[:-1], alpha=float(np.exp(res.x[-1])),
               loglik=-float(res.fun), k=len(start))


def model_set(cells: Cells, connectivity: dict[str, np.ndarray]) -> dict[str, Fit]:
    """Fit null, effort-only, area and one connectivity model per named covariate."""
    y = cells.counts
    one = np.ones((len(y), 1))
    effort = standardize(cells.effort)
    area = standardize(cells.covariates["log_patch"][:, None])
    fits = {"null": fit_nb(one, y), "effort": fit_nb(np.hstack([one, effort]), y),
            "area": fit_nb(np.hstack([one, effort, area]), y)}
    for name, values in connectivity.items():
        fits[name] = fit_nb(np.hstack([one, effort, standardize(values[:, None])]), y)
    return fits


def fold_loglik(cells: Cells, values: np.ndarray | None,
                labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return per-fold held-out and training log-likelihoods for effort plus ``values``.

    Covariates are standardized with training-fold statistics, so no information leaks from
    the held-out fold.
    """
    x_all = cells.effort if values is None else np.hstack([cells.effort, values[:, None]])
    test_scores, train_scores = [], []
    for fold in np.unique(labels):
        test = labels == fold
        train = ~test
        mean, sd = x_all[train].mean(0), x_all[train].std(0)
        sd = np.where(sd > 0, sd, 1.0)
        design = np.hstack([np.ones((len(x_all), 1)), (x_all - mean) / sd])
        fit = fit_nb(design[train], cells.counts[train])
        params = np.concatenate([fit.coef, [np.log(fit.alpha)]])
        test_scores.append(nb_loglik(params, design[test], cells.counts[test]))
        train_scores.append(fit.loglik)
    return np.array(test_scores), np.array(train_scores)


def heldout_loglik(cells: Cells, values: np.ndarray | None) -> np.ndarray:
    """Leave-one-state-out predictive log-likelihood of each state."""
    return fold_loglik(cells, values, np.array(cells.state))[0]


def block_folds(cells: Cells, folds: int = 10, block_deg: float = 1.0,
                seed: int = 0) -> np.ndarray:
    """Assign cells to folds by spatial blocks of ``block_deg`` degrees, blocks shuffled."""
    blocks = [f"{np.floor(a / block_deg)}:{np.floor(b / block_deg)}"
              for a, b in zip(cells.lat, cells.lng)]
    unique = sorted(set(blocks))
    order = np.random.default_rng(seed).permutation(len(unique))
    fold_of = {block: int(order[i] % folds) for i, block in enumerate(unique)}
    return np.array([fold_of[b] for b in blocks])


def report(fits: dict[str, Fit]) -> list[str]:
    """Format models ranked by AIC, with Akaike weights and the last coefficient."""
    best = min(f.aic for f in fits.values())
    weights = {k: np.exp(-(f.aic - best) / 2) for k, f in fits.items()}
    total = sum(weights.values())
    lines = []
    for name, fit in sorted(fits.items(), key=lambda kv: kv[1].aic):
        last = "" if fit.coef.size < 5 else f"  coef={fit.coef[-1]:+.3f}±{fit.se[-1]:.3f}"
        lines.append(f"  {name:22s} dAIC={fit.aic - best:9.2f}  weight={weights[name] / total:.3f}{last}")
    return lines
