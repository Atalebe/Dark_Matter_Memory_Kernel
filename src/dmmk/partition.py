from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import Tuple

@dataclass
class DomainPartition:
    box_size_mpc: float
    n_div: int

    @property
    def cell_size_mpc(self) -> float:
        return self.box_size_mpc / self.n_div

    def domain_ids(self, pos_mpc: np.ndarray) -> np.ndarray:
        """Map positions (N,3) in [0,box) to domain ids in [0, n_div^3)."""
        if pos_mpc.ndim != 2 or pos_mpc.shape[1] != 3:
            raise ValueError("pos_mpc must have shape (N,3)")
        x = np.floor(pos_mpc / self.cell_size_mpc).astype(int)
        x = np.clip(x, 0, self.n_div - 1)
        return x[:,0] + self.n_div * (x[:,1] + self.n_div * x[:,2])

    def domain_centers(self) -> np.ndarray:
        """Centers of domains in Mpc (n_div^3, 3)."""
        edges = (np.arange(self.n_div) + 0.5) * self.cell_size_mpc
        X, Y, Z = np.meshgrid(edges, edges, edges, indexing="ij")
        return np.vstack([X.ravel(), Y.ravel(), Z.ravel()]).T
