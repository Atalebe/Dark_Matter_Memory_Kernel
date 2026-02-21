#!/usr/bin/env python
from __future__ import annotations
import argparse
import pandas as pd
from dmmk.plotting import plot_A_tau_vs_L

def main():
    ap = argparse.ArgumentParser(description="Plot A and tau vs L_domain from fits CSV.")
    ap.add_argument("--fits", required=True, help="fits CSV produced by run")
    ap.add_argument("--fig-dir", default="figures", help="output dir for plots")
    ap.add_argument("--run-id", default="RUN", help="run id label")
    args = ap.parse_args()

    df = pd.read_csv(args.fits)
    plot_A_tau_vs_L(df, args.fig_dir, args.run_id)

if __name__ == "__main__":
    main()
