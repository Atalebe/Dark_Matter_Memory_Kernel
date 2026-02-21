from __future__ import annotations
import numpy as np
from scipy import integrate
from typing import Optional

def E(a: float, Om: float, Ol: float, Ok: float = 0.0) -> float:
    return np.sqrt(Om/a**3 + Ok/a**2 + Ol)

def cosmic_time_gyr_from_a(a: float, H0_km_s_Mpc: float, Om: float, Ol: float, Ok: float = 0.0) -> float:
    """Cosmic time t(a) in Gyr for flat/open/closed matter+Lambda.
    t(a) = ∫_0^a da' / (a' H(a')).
    """
    # Convert H0 to 1/Gyr
    # 1 Mpc = 3.085677581e19 km; 1 Gyr = 3.15576e16 s
    H0_s = H0_km_s_Mpc / 3.085677581e19
    H0_gyr = H0_s * 3.15576e16
    def integrand(ap):
        return 1.0 / (ap * H0_gyr * E(ap, Om, Ol, Ok))
    val, _ = integrate.quad(integrand, 1e-6, a, epsabs=1e-10, epsrel=1e-8, limit=200)
    return float(val)

def t_series_from_scale_factors(a_list, H0_km_s_Mpc: float, Om: float, Ol: float, Ok: float = 0.0):
    return np.array([cosmic_time_gyr_from_a(a, H0_km_s_Mpc, Om, Ol, Ok) for a in a_list], dtype=float)
