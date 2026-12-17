"""The five models estimated once and cached.

    fit = get_fit("M5")              # full sample 2000-2026
    fit = get_fit("M5", "train")     # 2000-2019, for the out-of-sample forecasts (notebook 5a)

| name        | model                                    | likelihood            | regime weights | priors |
|-------------|------------------------------------------|-----------------------|----------------|--------|
| M1          | Model 1, baseline CIR (notebook 4_1)     | point density         | -              | no     |
| M2          | Model 2, mixture (notebook 4_2)          | point density         | fixed pi       | no     |
| M3          | Model 3, mixture + priors (notebook 4_3) | point density         | fixed pi       | yes    |
| M4          | Model 4, Hamilton + priors (nb. 4_4)     | point density         | Hamilton       | yes    |
| M4_noprior  | Model 4 without priors (nb. 4_4)         | point density         | Hamilton       | no     |
| M4_rounding | Model 4 with rounding (nb. 4_5)          | rounding-aware        | Hamilton       | yes    |
| M5          | Model 5, K = 3 (notebook 4_5)            | rounding-aware        | Hamilton       | yes    |

"""
import hashlib
import json
import time
from dataclasses import dataclass, asdict, field

import numpy as np

from .config import DT, FITS, N_STARTS, SEED, TEST_START
from .notebooks import import_from

# the functions of the models, written out in the notebooks
load_rate = import_from("3b_data", "load_rate")
fit_cir, QL_cir, standard_errors, condition_number = import_from(
    "4_1_model1_cir", "fit_cir", "QL_cir", "standard_errors", "condition_number")
PHI_NAMES, QL_mixture, psi_to_phi, phi_to_psi, fit_ms_cir = import_from(
    "4_2_model2_mixture", "PHI_NAMES", "QL_mixture", "psi_to_phi", "phi_to_psi", "fit_ms_cir")
penalised, prior_mode, PRIOR_KAPPA, PRIOR_THETA, HALF_LIFE, THETA_RANGE = import_from(
    "4_3_model3_priors", "penalised", "prior_mode", "PRIOR_KAPPA", "PRIOR_THETA", "HALF_LIFE", "THETA_RANGE")
(penalised_HK, psi_names_HK, transition_matrix_K, stationary_K, QL_hamilton_density_K, fit_hamilton_K,
 se_stay_probabilities) = import_from(
    "4_4_model4_hamilton", "penalised_HK", "psi_names_HK", "transition_matrix_K", "stationary_K",
    "QL_hamilton_density_K", "fit_hamilton_K", "se_stay_probabilities")
penalised_K, QL_interval_K, QL_hamilton_interval_K, fit_ms_cir_K, standard_errors_at_boundary = import_from(
    "4_5_model5_three_regimes", "penalised_K", "QL_interval_K", "QL_hamilton_interval_K", "fit_ms_cir_K",
    "standard_errors_at_boundary")

VERSION = 1     # increase to invalidate every cached fit after a change to the estimation code


@dataclass
class Fit:
    """One estimated model. psi holds the reported parameters, in the order of names:
    M1 (kappa, theta, sigma); M2, M3 phi = (kappa_1, kappa_2, theta_1, theta_2, sigma_1, sigma_2, pi_1);
    Hamilton models psi_K = (kappa_1..K, theta_1..K, sigma_1..K, off-diagonal p_jk row by row)."""
    name: str
    sample: str
    K: int
    likelihood: str          # "density" (point density) or "interval" (rounding-aware)
    weights: str             # "none", "pi" (mixture) or "hamilton"
    names: list
    psi: list
    se: list                 # standard errors of psi (NaN where not available)
    QL: float                # the model's own quasi-log-likelihood at the estimate, without the priors
    QL_pen: float            # the maximised objective (QL plus the log priors, if any)
    condition_number: float  # of -H, the Hessian of the objective in psi
    k: int                   # number of estimated parameters
    seconds: float           # time taken to estimate
    se_stay: list = field(default_factory=list)   # Hamilton: delta-method s.e. of p_jj
    fixed: list = field(default_factory=list)     # parameters at the boundary, held fixed for the s.e.
    key: dict = field(default_factory=dict)

    @property
    def kappa(self):
        return np.asarray(self.psi[:self.K])

    @property
    def theta(self):
        return np.asarray(self.psi[self.K:2 * self.K])

    @property
    def sigma(self):
        return np.asarray(self.psi[2 * self.K:3 * self.K])

    @property
    def P(self):
        """Transition matrix of a Hamilton model (None for the others)."""
        return transition_matrix_K(self.psi, self.K) if self.weights == "hamilton" else None

    @property
    def pi(self):
        """Long-run share of each regime: estimated for the mixtures, stationary distribution of P otherwise."""
        if self.weights == "pi":
            return np.array([self.psi[-1], 1 - self.psi[-1]])
        if self.weights == "hamilton":
            return stationary_K(self.P)
        return np.ones(1)

    @property
    def durations(self):
        """Expected duration 1/(1 - p_jj) of each regime, in trading days (Hamilton models)."""
        return 1 / (1 - np.diag(self.P))

    def psi_8(self):
        """Mixtures: the 8-vector (kappa_1, ..., sigma_2, p_11, p_22) that QL_mixture takes."""
        return phi_to_psi(np.asarray(self.psi))


# ---------------------------------------------------------------- the data each fit is estimated on

def sample_rate(sample):
    """The 3M rate (decimals) for "full" (2000-2026) or "train" (2000-2019)."""
    rate, _ = load_rate()
    return rate if sample == "full" else rate[rate.index < TEST_START]


def cache_key(r, name):
    return dict(version=VERSION, model=name, N=len(r), data_sha1=hashlib.sha1(r.tobytes()).hexdigest()[:12],
                n_starts=N_STARTS, seed=SEED, dt=DT, half_life=list(HALF_LIFE), theta_range=list(THETA_RANGE))


# ---------------------------------------------------------------- estimation of each model

def _fit_M1(r, get):
    kappa, theta, sigma = fit_cir(r, DT)
    psi = np.array([kappa, theta, sigma])
    objective = lambda p: QL_cir(*p, r, DT)
    se, _, H = standard_errors(objective, psi)
    QL = objective(psi)
    return dict(K=1, likelihood="density", weights="none", names=["kappa", "theta", "sigma"], psi=psi, se=se,
                QL=QL, QL_pen=QL, condition_number=condition_number(H), k=3)


def _mixture_result(psi8, objective, r):
    # report the 7 identified parameters phi; the Hessian is taken with respect to them
    phi = psi_to_phi(psi8)
    se, _, H = standard_errors(lambda p: objective(phi_to_psi(p), r, DT), phi)
    return dict(K=2, likelihood="density", weights="pi", names=PHI_NAMES, psi=phi, se=se,
                QL=QL_mixture(psi8, r, DT), QL_pen=objective(psi8, r, DT), condition_number=condition_number(H), k=7)


def _fit_M2(r, get):
    psi8, *_ = fit_ms_cir(r, DT, QL_mixture)
    return _mixture_result(psi8, QL_mixture, r)


def _fit_M3(r, get):
    # The random starts draw theta_j from [min r, max r], so they rarely start close to the prior mode,
    # where the penalised optimum lies. One extra start is therefore optimised as well: the Model 2 estimate
    # with slow mean reversion (kappa_j = 0.01) towards the prior mode of theta. The better optimum is kept.
    objective = penalised(QL_mixture)
    psi_random, value_random, *_ = fit_ms_cir(r, DT, objective)
    m2 = get("M2")
    theta_mode = prior_mode(PRIOR_THETA)
    seed = np.r_[0.01, 0.01, theta_mode, theta_mode, m2.sigma, m2.psi_8()[6:]]
    psi_seed, value_seed, *_ = fit_ms_cir(r, DT, objective, n_starts=0, extra_starts=[seed])
    psi8 = psi_seed if value_seed > value_random else psi_random
    return _mixture_result(psi8, objective, r)


def _hamilton_result(psi, objective, K, likelihood, r):
    # objective(psi) is the maximised function; QL is the model's own likelihood without the priors
    se, cov, H, free = standard_errors_at_boundary(objective, psi, K)
    names = psi_names_HK(K)
    QL = QL_hamilton_density_K if likelihood == "density" else QL_hamilton_interval_K
    return dict(K=K, likelihood=likelihood, weights="hamilton", names=names, psi=psi, se=se,
                se_stay=se_stay_probabilities(cov, K), fixed=[n for n, f in zip(names, free) if not f],
                condition_number=condition_number(H), k=3 * K + K * (K - 1),
                QL_pen=objective(psi), QL=QL(psi, r, DT, K))


def _fit_M4(r, get):
    # seeded with the Model 3 estimate and a persistent chain (p_12 = p_21 = 0.02), plus the random starts
    objective = penalised_HK(QL_hamilton_density_K)
    m3 = get("M3")
    psi, *_ = fit_hamilton_K(r, DT, objective, 2, extra_starts=[np.r_[m3.psi[:6], 0.02, 0.02]])
    return _hamilton_result(psi, lambda p: objective(p, r, DT, 2), 2, "density", r)


def _fit_M4_noprior(r, get):
    psi, *_ = fit_hamilton_K(r, DT, QL_hamilton_density_K, 2, extra_starts=[np.r_[get("M2").psi[:6], 0.02, 0.02]])
    return _hamilton_result(psi, lambda p: QL_hamilton_density_K(p, r, DT, 2), 2, "density", r)


def _fit_M4_rounding(r, get):
    objective = penalised_HK(QL_hamilton_interval_K)
    psi, *_ = fit_hamilton_K(r, DT, objective, 2, extra_starts=[get("M4").psi])
    return _hamilton_result(psi, lambda p: objective(p, r, DT, 2), 2, "interval", r)


def _fit_M5(r, get):
    # seeded with the three-regime rounding-aware mixture and a persistent chain (p_jk = 0.01), plus the
    # random starts
    objective = penalised_HK(QL_hamilton_interval_K)
    phi3, *_ = fit_ms_cir_K(r, DT, penalised_K(QL_interval_K), 3)
    psi, *_ = fit_hamilton_K(r, DT, objective, 3, extra_starts=[np.r_[phi3[:9], [0.01] * 6]])
    return _hamilton_result(psi, lambda p: objective(p, r, DT, 3), 3, "interval", r)


ESTIMATORS = {"M1": _fit_M1, "M2": _fit_M2, "M3": _fit_M3, "M4": _fit_M4, "M4_noprior": _fit_M4_noprior,
              "M4_rounding": _fit_M4_rounding, "M5": _fit_M5}
MODELS_FULL = list(ESTIMATORS)                       # every model on the full sample
MODELS_TRAIN = ["M1", "M2", "M3", "M4", "M5"]        # out of sample (M2 only as the seed of M3)


# ---------------------------------------------------------------- cache

def _to_json(value):
    if isinstance(value, np.ndarray):
        return [None if np.isnan(v) else float(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return None if np.isnan(value) else float(value)
    return value


def get_fit(name, sample="full", refit=False, verbose=True):
    """The estimate of model `name` on `sample` ("full" or "train"), from the cache if it is up to date."""
    r = sample_rate(sample).to_numpy()
    key = cache_key(r, name)
    path = FITS / f"{name}_{sample}.json"
    if path.exists() and not refit:
        saved = json.loads(path.read_text())
        if saved["key"] == key:
            saved["se"] = [np.nan if v is None else v for v in saved["se"]]
            return Fit(**saved)
        if verbose:
            print(f"{path.name}: data or settings changed, re-estimating")

    if verbose:
        print(f"estimating {name} on the {sample} sample ...", flush=True)
    start = time.time()
    result = ESTIMATORS[name](r, lambda other: get_fit(other, sample, verbose=verbose))
    result = {k: _to_json(v) for k, v in result.items()}
    fit = Fit(name=name, sample=sample, seconds=round(time.time() - start, 1), key=key, **result)
    FITS.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(fit), indent=1))
    if verbose:
        print(f"   {name} ({sample}): QL = {fit.QL:.2f}, sigma = {np.round(fit.sigma, 4)}, {fit.seconds:.0f} s",
              flush=True)
    fit.se = [np.nan if v is None else v for v in fit.se]
    return fit


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Estimate every model and cache the fits.")
    parser.add_argument("--sample", choices=["full", "train", "both"], default="both")
    parser.add_argument("--refit", action="store_true", help="ignore the cached fits")
    args = parser.parse_args()
    samples = ["full", "train"] if args.sample == "both" else [args.sample]
    for sample in samples:
        for name in (MODELS_FULL if sample == "full" else MODELS_TRAIN):
            get_fit(name, sample, refit=args.refit)
