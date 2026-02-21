from __future__ import annotations
import os
from typing import Iterable, List

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def chunks(lst: List, n: int):
    for i in range(0, len(lst), n):
        yield lst[i:i+n]
