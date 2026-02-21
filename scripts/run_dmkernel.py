#!/usr/bin/env python
from __future__ import annotations
import argparse
import os

from dmmk.config import load_config
from dmmk.pipeline import run_fit
from dmmk.plotting import plot_A_tau_vs_L
from dmmk.logging import info, err

def main():
    ap = argparse.ArgumentParser(description="Run DM memory kernel pipeline (Run 1).")
    ap.add_argument("--config", required=True, help="Path to YAML config.")
    ap.add_argument("--run-id", required=True, help="Run ID, e.g. DMKERNEL-20260221-01")
    args = ap.parse_args()

    cfg = load_config(args.config)

    # v1 expects snapshots under tng_local.snapshots
    if cfg.get("io", {}).get("mode") == "tng_local":
        if "snapshots" not in cfg.get("tng_local", {}):
            err("Config missing tng_local.snapshots (list of snapshot numbers).")
            err("Example: tng_local: {snapshots: [33,40,50,59,67,72,78,84,91,99]}")
            raise SystemExit(2)

    df = run_fit(cfg, args.run_id)
    info("Fit complete. Summary:")
    info(str(df))

    if cfg.get("plots", {}).get("enabled", True):
        plot_A_tau_vs_L(df, cfg["run"]["figures_dir"], args.run_id)
        info(f"Plots written to {cfg['run']['figures_dir']}")

if __name__ == "__main__":
    main()
