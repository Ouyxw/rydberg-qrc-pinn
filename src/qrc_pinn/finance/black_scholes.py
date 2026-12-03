"""No-dividend European call reference in remaining-time coordinates.

Prices use the currency of K; tau is in years. No quantum backend is imported.
"""
from dataclasses import asdict, dataclass

import numpy as np
from scipy.special import ndtr


@dataclass(frozen=True)
class BSParameters:
    K: float = 50.0
    r: float = 0.05
    sigma: float = 0.2
    T: float = 1.0
    s_max: float = 3.0

    def __post_init__(self):
        values = np.array(list(asdict(self).values()), dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Financial parameters must be finite")
        if self.K <= 0 or self.sigma <= 0 or self.T <= 0 or self.s_max <= 1:
            raise ValueError("Require K, sigma, T > 0 and s_max > 1")


def reference(S, tau, params=BSParameters()):
    """Broadcast inputs; return V, u, Delta/Gamma and validity masks.

    At expiry away from K, payoff derivatives are 0/1 and 0. At the kink
    both derivatives are NaN/masked. At S=0 and tau>0 use right-hand limits.
    """
    S, tau = np.broadcast_arrays(np.asarray(S, float), np.asarray(tau, float))
    if not (np.isfinite(S).all() and np.isfinite(tau).all()):
        raise ValueError("Coordinates must be finite")
    if np.any(S < 0) or np.any(tau < 0):
        raise ValueError("Require S >= 0 and tau >= 0")
    price = np.array(np.maximum(S - params.K, 0.0), copy=True)
    delta = np.where(S > params.K, 1.0, 0.0)
    gamma = np.zeros_like(S)
    positive = (S > 0) & (tau > 0)
    sp, tp = S[positive], tau[positive]
    root = params.sigma * np.sqrt(tp)
    d1 = (np.log(sp / params.K) + (params.r + params.sigma**2 / 2) * tp) / root
    d2 = d1 - root
    # The put-parity branch avoids cancellation for deep ITM calls.
    call = sp * ndtr(d1) - params.K * np.exp(-params.r * tp) * ndtr(d2)
    parity = sp - params.K * np.exp(-params.r * tp)
    put = params.K * np.exp(-params.r * tp) * ndtr(-d2) - sp * ndtr(-d1)
    price = price.copy()
    price[positive] = np.where(d1 > 0, parity + put, call)
    delta = delta.copy()
    delta[positive] = ndtr(d1)
    gamma[positive] = np.exp(-d1**2 / 2) / (np.sqrt(2 * np.pi) * sp * root)
    kink = (tau == 0) & (S == params.K)
    delta[kink] = np.nan
    gamma[kink] = np.nan
    return {"price": price, "u": price / params.K, "delta": delta,
            "gamma": gamma, "delta_valid": ~kink, "gamma_valid": ~kink}


def payoff(s):
    return np.maximum(np.asarray(s) - 1.0, 0.0)


def upper_boundary(tau, params=BSParameters()):
    return params.s_max - np.exp(-params.r * np.asarray(tau))


def recover_units(u, u_s, u_ss, params=BSParameters()):
    """V=K*u, Delta=u_s, Gamma=u_ss/K (works with arrays or tensors)."""
    return params.K * u, u_s, u_ss / params.K


def pde_residual(s, u, u_tau, u_s, u_ss, params=BSParameters()):
    """Backend-independent linear operator, with tau=T-t, NOT calendar t."""
    return u_tau - 0.5 * params.sigma**2 * s**2 * u_ss - params.r * s * u_s + params.r * u
