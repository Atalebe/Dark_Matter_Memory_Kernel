from __future__ import annotations
import glob
import h5py
import numpy as np
from typing import Dict, List, Tuple, Optional

def _read_header_any(file_path: str) -> Dict[str, float]:
    with h5py.File(file_path, "r") as f:
        hdr = f["Header"].attrs
        out = {}
        # scale factor is commonly Time; Redshift also present
        if "Time" in hdr:
            out["a"] = float(hdr["Time"])
        if "Redshift" in hdr:
            out["z"] = float(hdr["Redshift"])
        if "BoxSize" in hdr:
            out["BoxSize"] = float(hdr["BoxSize"])
        if "HubbleParam" in hdr:
            out["h"] = float(hdr["HubbleParam"])
        if "Omega0" in hdr:
            out["Omega0"] = float(hdr["Omega0"])
        if "OmegaLambda" in hdr:
            out["OmegaLambda"] = float(hdr["OmegaLambda"])
        if "OmegaBaryon" in hdr:
            out["OmegaBaryon"] = float(hdr["OmegaBaryon"])
    return out

def list_snapshot_chunks(snapshot_dir: str, glob_pattern: str, snap: int) -> List[str]:
    pat = glob_pattern.format(snap=snap)
    full = f"{snapshot_dir.rstrip('/')}/{pat}"
    files = sorted(glob.glob(full))
    if len(files) == 0:
        raise FileNotFoundError(f"No snapshot chunks matched: {full}")
    return files

def read_dm_particles(chunks: List[str], ptype: int = 1, fields=("Coordinates","Velocities"),
                      downsample_fraction: float = 1.0,
                      subbox_mpc: Optional[Tuple[float,float,float,float,float,float]] = None,
                      units: Dict[str, float] | None = None) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Read DM particle Coordinates and Velocities from TNG-style HDF5 chunks.
    Returns (pos_mpc, vel_kms, header_info).
    Units:
      - If coord units are ckpc/h, provide units={'coord':'ckpc_h','hubble_param':h,'box_size_mpc':...}
    """
    if units is None:
        units = {}

    # Header from first chunk
    hdr = _read_header_any(chunks[0])

    pos_list = []
    vel_list = []
    rng = np.random.default_rng(0)

    for fp in chunks:
        with h5py.File(fp, "r") as f:
            gname = f"PartType{ptype}"
            if gname not in f:
                continue
            g = f[gname]
            coords = g[fields[0]][:]
            vels = g[fields[1]][:]

            # Downsample
            if downsample_fraction < 1.0:
                n = coords.shape[0]
                keep = rng.random(n) < downsample_fraction
                coords = coords[keep]
                vels = vels[keep]

            pos_list.append(coords)
            vel_list.append(vels)

    if len(pos_list) == 0:
        raise RuntimeError("No DM particles found in provided chunks.")

    pos = np.concatenate(pos_list, axis=0)
    vel = np.concatenate(vel_list, axis=0)

    # Convert coordinates to Mpc
    coord_unit = units.get("coord", "mpc")
    if coord_unit == "ckpc_h":
        # coords in ckpc/h -> Mpc: (ckpc/h) * (1e-3) / h
        h = float(units.get("hubble_param", hdr.get("h", 1.0)))
        pos_mpc = pos * 1e-3 / h
    else:
        pos_mpc = pos.astype(float)

    # Velocities: assume km/s already for TNG, otherwise user can adjust
    vel_kms = vel.astype(float)

    # Subbox selection in Mpc (xmin,xmax,ymin,ymax,zmin,zmax)
    if subbox_mpc is not None:
        xmin,xmax,ymin,ymax,zmin,zmax = subbox_mpc
        m = (pos_mpc[:,0]>=xmin)&(pos_mpc[:,0]<xmax)&(pos_mpc[:,1]>=ymin)&(pos_mpc[:,1]<ymax)&(pos_mpc[:,2]>=zmin)&(pos_mpc[:,2]<zmax)
        pos_mpc = pos_mpc[m]
        vel_kms = vel_kms[m]

    return pos_mpc, vel_kms, hdr
