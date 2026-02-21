from __future__ import annotations
import pandas as pd
import numpy as np
from typing import Tuple

def read_external_series(csv_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    df = pd.read_csv(csv_path)
    for col in ["t_gyr", "source", "target"]:
        if col not in df.columns:
            raise ValueError(f"External series CSV must contain column '{col}'")
    return df["t_gyr"].to_numpy(float), df["source"].to_numpy(float), df["target"].to_numpy(float)

def write_series(csv_path: str, t_gyr, source, target) -> None:
    df = pd.DataFrame({"t_gyr": t_gyr, "source": source, "target": target})
    df.to_csv(csv_path, index=False)
