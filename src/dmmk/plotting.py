from __future__ import annotations
import os
import pandas as pd
import matplotlib.pyplot as plt

def plot_A_tau_vs_L(df: pd.DataFrame, fig_dir: str, run_id: str) -> None:
    os.makedirs(fig_dir, exist_ok=True)

    d = df.dropna(subset=["L_domain_mpc"]).sort_values("L_domain_mpc")

    # A vs L
    plt.figure()
    plt.errorbar(d["L_domain_mpc"], d["A"], yerr=d["A_err"], fmt="o")
    plt.xlabel("L_domain [Mpc]")
    plt.ylabel("A")
    plt.title(f"{run_id}: A vs L_domain")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, f"{run_id}_A_vs_L.pdf"))
    plt.close()

    # tau vs L
    plt.figure()
    plt.errorbar(d["L_domain_mpc"], d["tau_gyr"], yerr=d["tau_err"], fmt="o")
    plt.xlabel("L_domain [Mpc]")
    plt.ylabel("tau [Gyr]")
    plt.title(f"{run_id}: tau vs L_domain")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, f"{run_id}_tau_vs_L.pdf"))
    plt.close()
