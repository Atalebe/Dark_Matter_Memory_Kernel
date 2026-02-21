from __future__ import annotations
import os
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple
from tqdm import tqdm

from .logging import info, warn
from .utils import ensure_dir
from .partition import DomainPartition
from .dm_stats import velocity_dispersion_per_domain, grid_velocity_field, shear_proxy_from_vgrid
from .io_series import read_external_series, write_series
from .volterra import fit_exp1, bootstrap_fit_exp1

def _domain_scales(cfg: Dict[str, Any]) -> List[int]:
    mode = cfg["domain"]["mode"]
    if mode == "n_div":
        return list(cfg["domain"]["n_div"])
    if mode == "L_domain":
        raise NotImplementedError("L_domain mode not implemented in v1 (use n_div).")
    raise ValueError(f"Unknown domain.mode: {mode}")

def build_series_from_snapshots(cfg: Dict[str, Any], run_id: str) -> Dict[int, Dict[str, Any]]:
    """Return per-scale dict: for each n_div -> {times, source_box, target_box, source_domains, target_domains}."""
    from .adapters.tng_local import list_snapshot_chunks, read_dm_particles
    from .cosmology import cosmic_time_gyr_from_a

    snaps = cfg.get("snapshots", cfg.get("tng_local", {}).get("snapshots", None))
    # In v1, snapshots list is inferred from config key if present; if not, user should edit.
    # We'll support common key `tng_local.snapshots`.
    if snaps is None:
        snaps = cfg.get("tng_local", {}).get("snapshots", None)
    if snaps is None:
        raise ValueError("Provide snapshots list as tng_local.snapshots: [33,40,50,...]")

    tcfg = cfg["time"]
    io_cfg = cfg["tng_local"]

    # Determine times
    times = []
    a_list = []
    header0 = None

    # We need to read at least one header to get cosmology defaults if user didn't specify.
    # We'll read first snapshot header as we go.
    for snap in snaps:
        chunks = list_snapshot_chunks(io_cfg["snapshot_dir"], io_cfg["snapshot_glob"], snap)
        # read header only (cheap): open first chunk
        from .adapters.tng_local import _read_header_any
        hdr = _read_header_any(chunks[0])
        header0 = header0 or hdr
        a = float(hdr.get("a", np.nan))
        a_list.append(a)

    if tcfg["mode"] == "manual":
        table = pd.read_csv(tcfg["manual_table_csv"])
        m = {int(r["snap"]): float(r["t_gyr"]) for _, r in table.iterrows()}
        for snap in snaps:
            times.append(m[snap])
    else:
        # from header scale factors
        H0 = float(cfg.get("cosmology", {}).get("H0_km_s_Mpc", 67.74))
        Om = float(cfg.get("cosmology", {}).get("Omega_m", header0.get("Omega0", 0.3089)))
        Ol = float(cfg.get("cosmology", {}).get("Omega_L", header0.get("OmegaLambda", 0.6911)))
        for a in a_list:
            times.append(cosmic_time_gyr_from_a(a, H0, Om, Ol))

    times = np.array(times, dtype=float)

    # For each scale, compute per-domain source/target at each time
    scales = _domain_scales(cfg)
    out = {}

    units = io_cfg.get("units", {})
    downfrac = float(io_cfg["selection"]["downsample_fraction"])
    subbox = io_cfg["selection"].get("subbox_mpc", None)
    if subbox is not None:
        subbox = tuple(subbox)

    box_size_mpc = float(io_cfg["box_size_mpc"])
    n_grid = int(cfg["grid"]["n_grid"])
    ptype = int(io_cfg["particle_type"])

    info(f"Snapshots: {snaps}")
    info(f"Times (Gyr): {np.round(times, 4).tolist()}")
    info(f"Downsample fraction: {downfrac}")
    if subbox is not None:
        info(f"Subbox (Mpc): {subbox}")

    for n_div in scales:
        n_domains = n_div**3
        source_domains = np.full((n_domains, len(snaps)), np.nan, dtype=float)
        target_domains = np.full((n_domains, len(snaps)), np.nan, dtype=float)
        source_box = np.zeros(len(snaps), dtype=float)
        target_box = np.zeros(len(snaps), dtype=float)

        part = DomainPartition(box_size_mpc=box_size_mpc, n_div=n_div)

        info(f"Building series for n_div={n_div} (domains={n_domains})")

        for ti, snap in enumerate(tqdm(snaps, desc=f"n_div={n_div}")):
            chunks = list_snapshot_chunks(io_cfg["snapshot_dir"], io_cfg["snapshot_glob"], snap)
            pos_mpc, vel_kms, hdr = read_dm_particles(
                chunks, ptype=ptype,
                fields=tuple(io_cfg["fields"]),
                downsample_fraction=downfrac,
                subbox_mpc=subbox,
                units=units
            )

            # domain ids
            dom_id = part.domain_ids(pos_mpc)

            # target: stress scalar sigma^2 per domain
            sig2 = velocity_dispersion_per_domain(vel_kms, dom_id, n_domains)
            target_domains[:, ti] = sig2
            target_box[ti] = np.nanmean(sig2)

            # source: shear proxy from grid velocity field (box-level scalar)
            vgrid, counts = grid_velocity_field(pos_mpc, vel_kms, box_size_mpc, n_grid)
            shear = shear_proxy_from_vgrid(vgrid, box_size_mpc)
            source_box[ti] = shear
            # per-domain source in v1: use the same box scalar for all domains (first detection).
            # Later: compute per-domain gradients on a matched grid.
            source_domains[:, ti] = shear

        out[n_div] = dict(
            times=times,
            source_box=source_box,
            target_box=target_box,
            source_domains=source_domains,
            target_domains=target_domains,
        )

    return out

def run_fit(cfg: Dict[str, Any], run_id: str) -> pd.DataFrame:
    """Main pipeline: build (or read) series, then fit kernel per scale."""
    run_cfg = cfg["run"]
    out_dir = run_cfg["output_dir"]
    fig_dir = run_cfg["figures_dir"]
    ensure_dir(out_dir)
    ensure_dir(fig_dir)

    mode = cfg["io"]["mode"]
    results = []

    if mode == "external_series":
        series_csv = cfg["io"]["series_csv"]
        t, src, tgt = read_external_series(series_csv)
        # treat as one scale
        fr = fit_exp1(t, src, tgt)
        results.append(dict(
            run_id=run_id, dataset="external_series",
            snapshot_min=np.nan, snapshot_max=np.nan,
            n_div=np.nan, L_domain_mpc=np.nan,
            sigma_definition="external",
            A=fr.A, tau_gyr=fr.tau, A_err=fr.A_err, tau_err=fr.tau_err,
            fit_loss=fr.loss, n_domains=np.nan, seed=run_cfg.get("random_seed", 0),
            notes=""
        ))
        return pd.DataFrame(results)

    # snapshot mode
    series_per_scale = build_series_from_snapshots(cfg, run_id)

    for n_div, series in series_per_scale.items():
        t = series["times"]
        src = series["source_box"]
        tgt = series["target_box"]

        fr = fit_exp1(t, src, tgt)

        # Bootstrap over domains (optional)
        bcfg = cfg["fit"]["bootstrap"]
        A_err = fr.A_err
        tau_err = fr.tau_err
        if bcfg.get("enabled", True):
            boot = bootstrap_fit_exp1(
                t,
                series["source_domains"],
                series["target_domains"],
                n_boot=int(bcfg.get("n_boot", 200)),
                frac=float(bcfg.get("sample_domains_fraction", 0.7)),
                seed=int(run_cfg.get("random_seed", 0))
            )
            A_err = float(np.nanstd(boot["A"]))
            tau_err = float(np.nanstd(boot["tau"]))

        L_domain_mpc = float(cfg["tng_local"]["box_size_mpc"]) / int(n_div)

        results.append(dict(
            run_id=run_id, dataset="tng_local",
            snapshot_min=int(cfg["tng_local"]["snapshots"][0]) if "snapshots" in cfg["tng_local"] else np.nan,
            snapshot_max=int(cfg["tng_local"]["snapshots"][-1]) if "snapshots" in cfg["tng_local"] else np.nan,
            n_div=int(n_div), L_domain_mpc=L_domain_mpc,
            sigma_definition=cfg["series"]["target"],
            A=fr.A, tau_gyr=fr.tau, A_err=A_err, tau_err=tau_err,
            fit_loss=fr.loss, n_domains=int(n_div**3), seed=run_cfg.get("random_seed", 0),
            notes="source=box_shear_proxy (v1)"
        ))

        # Save series for this scale
        series_path = os.path.join(out_dir, f"{run_id}_nDiv{n_div}_series.csv")
        df_series = pd.DataFrame({"t_gyr": t, "source": src, "target": tgt})
        df_series.to_csv(series_path, index=False)

    df = pd.DataFrame(results)
    fits_path = os.path.join(out_dir, f"{run_id}_fits.csv")
    df.to_csv(fits_path, index=False)
    return df
