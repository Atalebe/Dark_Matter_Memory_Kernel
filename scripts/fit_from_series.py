#!/usr/bin/env python
from __future__ import annotations
import argparse
import pandas as pd
from dmmk.io_series import read_external_series
from dmmk.volterra import fit_exp1
from dmmk.logging import info

def main():
    ap = argparse.ArgumentParser(description="Fit exp1 kernel from (t, source, target) CSV.")
    ap.add_argument("--series", required=True, help="CSV with t_gyr,source,target")
    args = ap.parse_args()

    t, src, tgt = read_external_series(args.series)
    fr = fit_exp1(t, src, tgt)
    info(f"A={fr.A:.6g} +/- {fr.A_err:.6g}, tau={fr.tau:.6g} +/- {fr.tau_err:.6g}, loss={fr.loss:.6g}")

if __name__ == "__main__":
    main()
