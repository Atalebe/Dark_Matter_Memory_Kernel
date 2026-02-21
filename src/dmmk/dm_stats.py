from __future__ import annotations
import numpy as np
from typing import Dict, Tuple

def velocity_dispersion_per_domain(vel_kms: np.ndarray, dom_id: np.ndarray, n_domains: int) -> np.ndarray:
    """Compute scalar velocity dispersion sigma^2 = <|v-<v>|^2> per domain.
    Returns array (n_domains,) with NaN where domain has <2 particles.
    """
    out = np.full(n_domains, np.nan, dtype=float)
    for d in range(n_domains):
        mask = dom_id == d
        if mask.sum() < 2:
            continue
        v = vel_kms[mask]
        vmean = v.mean(axis=0)
        dv2 = np.sum((v - vmean)**2, axis=1)
        out[d] = dv2.mean()
    return out

def grid_velocity_field(pos_mpc: np.ndarray, vel_kms: np.ndarray, box_size_mpc: float, n_grid: int) -> Tuple[np.ndarray, np.ndarray]:
    """Build grid-averaged velocity field on an n_grid^3 mesh.
    Returns (v_grid, counts) where v_grid shape is (n_grid,n_grid,n_grid,3).
    """
    v_grid = np.zeros((n_grid, n_grid, n_grid, 3), dtype=float)
    counts = np.zeros((n_grid, n_grid, n_grid), dtype=int)

    cell = box_size_mpc / n_grid
    idx = np.floor(pos_mpc / cell).astype(int)
    idx = np.clip(idx, 0, n_grid - 1)

    for i in range(pos_mpc.shape[0]):
        ix, iy, iz = idx[i]
        v_grid[ix, iy, iz] += vel_kms[i]
        counts[ix, iy, iz] += 1

    nonzero = counts > 0
    v_grid[nonzero] /= counts[nonzero][..., None]
    return v_grid, counts

def shear_proxy_from_vgrid(v_grid: np.ndarray, box_size_mpc: float) -> float:
    """Compute a simple shear proxy <|∇v|^2> from grid velocity field.
    Uses finite differences with periodic wrap.
    """
    n = v_grid.shape[0]
    dx = box_size_mpc / n

    # Periodic gradients
    def grad(f):
        return (np.roll(f, -1, axis=0) - np.roll(f, 1, axis=0)) / (2*dx),                (np.roll(f, -1, axis=1) - np.roll(f, 1, axis=1)) / (2*dx),                (np.roll(f, -1, axis=2) - np.roll(f, 1, axis=2)) / (2*dx)

    gx = gy = gz = None
    # For each velocity component, compute gradient and accumulate squared norm
    accum = 0.0
    for c in range(3):
        fx = v_grid[..., c]
        dfx, dfy, dfz = grad(fx)
        accum += dfx**2 + dfy**2 + dfz**2

    return float(np.nanmean(accum))
