from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import Tuple, Dict, Optional
from scipy.optimize import least_squares

def _conv_matrix(times: np.ndarray) -> np.ndarray:
    """Return Δt weights for Riemann sum.
    For snapshots, use forward differences with last repeated.
    """
    dt = np.diff(times)
    if dt.size == 0:
        raise ValueError("Need at least 2 time points to fit kernel.")
    dt = np.append(dt, dt[-1])
    return dt

def model_exp1(times: np.ndarray, source: np.ndarray, A: float, tau: float) -> np.ndarray:
    """y_i = sum_{j<=i} A exp(-(t_i-t_j)/tau) * source_j * dt_j"""
    t = times
    dt = _conv_matrix(t)
    n = len(t)
    y = np.zeros(n, dtype=float)
    for i in range(n):
        dT = t[i] - t[:i+1]
        K = A * np.exp(-dT / tau)
        y[i] = np.sum(K * source[:i+1] * dt[:i+1])
    return y

@dataclass
class FitResult:
    A: float
    tau: float
    A_err: float
    tau_err: float
    loss: float

def fit_exp1(times: np.ndarray, source: np.ndarray, target: np.ndarray,
             A0: float = -0.1, tau0: float = 1.0,
             bounds: Tuple[Tuple[float,float], Tuple[float,float]] = ((-np.inf, 1e-6), (np.inf, 1e3))) -> FitResult:
    times = np.asarray(times, dtype=float)
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)

    # Center/scale for numerical stability (keep sign info)
    # Source scaling only
    sscale = np.nanstd(source)
    if not np.isfinite(sscale) or sscale == 0:
        sscale = 1.0
    src = source / sscale
    tgt = target

    def residual(p):
        A, tau = p
        yhat = model_exp1(times, src, A, tau)
        return (yhat - tgt)

    lo, hi = bounds
    res = least_squares(residual, x0=np.array([A0, tau0], dtype=float),
                        bounds=(np.array(lo), np.array(hi)),
                        loss="soft_l1", f_scale=1.0, max_nfev=10000)

    A_fit, tau_fit = res.x
    # Undo source scaling: model uses A * (source/sscale), so A_true = A_fit / sscale
    A_true = A_fit / sscale
    tau_true = tau_fit

    # crude covariance from jacobian
    A_err = np.nan
    tau_err = np.nan
    try:
        J = res.jac
        # approximate covariance: (J^T J)^{-1} * s^2
        r = res.fun
        dof = max(1, len(r) - 2)
        s2 = np.sum(r**2) / dof
        cov = np.linalg.inv(J.T @ J) * s2
        A_err = np.sqrt(cov[0,0]) / sscale
        tau_err = np.sqrt(cov[1,1])
    except Exception:
        pass

    loss = float(np.sum(res.fun**2))
    return FitResult(A=A_true, tau=tau_true, A_err=float(A_err), tau_err=float(tau_err), loss=loss)

def bootstrap_fit_exp1(times: np.ndarray, source_domains: np.ndarray, target_domains: np.ndarray,
                       n_boot: int = 200, frac: float = 0.7, seed: int = 0) -> Dict[str, np.ndarray]:
    """Bootstrap over domains.
    source_domains: (n_domains, n_times)  per-domain source
    target_domains: (n_domains, n_times)  per-domain target
    Returns dict with arrays of A and tau.
    """
    rng = np.random.default_rng(seed)
    n_domains = source_domains.shape[0]
    k = max(2, int(frac * n_domains))
    A_samp = np.zeros(n_boot)
    tau_samp = np.zeros(n_boot)
    for b in range(n_boot):
        idx = rng.choice(n_domains, size=k, replace=True)
        src = np.nanmean(source_domains[idx], axis=0)
        tgt = np.nanmean(target_domains[idx], axis=0)
        fr = fit_exp1(times, src, tgt)
        A_samp[b] = fr.A
        tau_samp[b] = fr.tau
    return {"A": A_samp, "tau": tau_samp}
