# Dark_Matter_Memory_Kernel

Simulation-first, data-driven logbook + pipeline to extract **non-Markovian (memory-kernel) closures** directly from the **dark matter sector**.

This repo is designed so **Run 1** can be executed end-to-end on *small* DM particle samples first (sub-box, downsample, or a few snapshot chunks),
then scaled up once the mechanism stabilizes.

## What this repo does (v1)
- Builds **DM-only time series** from simulation snapshots:
  - **Target** (response): DM velocity-dispersion stress scalar `P(t) = <sigma_v^2>` (per-domain + box-mean)
  - **Source** (driver): coarse-grained velocity-gradient proxy `S(t) = <|∇v|^2>` from grid-averaged velocity fields
- Fits a **causal Volterra memory kernel** (minimal: single exponential)
  - `K(Δt) = A * exp(-Δt/τ) * Θ(Δt)`
- Produces:
  - `fits.csv` with `A, τ` and uncertainties
  - diagnostic plots and residuals

> If you already have a preferred response (e.g., δH² from a backreaction pipeline),
> you can bypass snapshot parsing and feed your own `(t, source, target)` CSV.

## Quick start (local snapshots)
```bash
git clone https://github.com/Atalebe/Dark_Matter_Memory_Kernel
cd Dark_Matter_Memory_Kernel

# Option A: conda
conda env create -f environment.yml
conda activate dmmk

# Option B: venv
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# Edit the config to point at your local snapshot directory
cp configs/dmkernel_tng_local_v1.yaml configs/local.yaml

# Run 1: build time series + fit kernel (single scale by default)
python scripts/run_dmkernel.py --config configs/local.yaml --run-id DMKERNEL-$(date +%Y%m%d)-01
```

## Repository layout
- `configs/` : YAML configs (paths, snapshots, scale ladder, downsampling)
- `scripts/` : runnable entrypoints (Run 1, fitting, plotting)
- `src/dmmk/` : library code (I/O, partitioning, time conversion, fitting)
- `data/raw/` : place raw simulation files or symbolic links (not committed)
- `data/derived/` : derived time series and fit outputs (not committed by default)
- `figures/` : plots (not committed by default)

## Inputs supported (v1)
### 1) Local HDF5 snapshots (TNG-style)
Config fields:
- `snapshot_dir`
- `snapshot_glob` (glob for chunks)
- `particle_type` (DM is 1)
- `fields`: `Coordinates`, `Velocities`
- `downsample_fraction` (start small!)

### 2) External time series (bring-your-own)
Provide a CSV with columns:
- `t_gyr, source, target`
and set `io.mode: external_series` in the config.

## Outputs
- `data/derived/dm_kernel/<RUNID>_series.csv`
- `data/derived/dm_kernel/<RUNID>_fits.csv`
- `figures/<RUNID>_A_vs_L.pdf`
- `figures/<RUNID>_tau_vs_L.pdf`
- `figures/<RUNID>_fit_residuals.pdf`

## License
MIT (see `LICENSE`).

