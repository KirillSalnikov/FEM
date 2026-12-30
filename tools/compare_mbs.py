#!/usr/bin/env python3
"""Compare a single FEM diagram or D6h transition matrix to MBS-fast. No rescaling."""

import argparse
import json
from pathlib import Path

import numpy as np

from read_femt import Matrix


def coefficient_error(fem, mbs):
    """Compare equal orders by rows, restoring the multiplicity of mirror sectors."""
    t = Matrix(fem)
    h = t.info
    if not (h["rotations"] == 6 and h["vertical"] and h["horizontal"]):
        raise ValueError("the NPZ comparison requires D6h symmetry in both files")
    delta = norm = 0.
    with np.load(mbs, allow_pickle=False) as ref:
        if not np.array_equal(ref["modes"].T, t.in_modes):
            raise ValueError("different input modes")
        l, m, p = t.in_modes.T
        lookup = np.empty(t.shape[1], dtype=int)
        for group in range(4):
            for parity in range(2):
                block = ref[f"s{group}p{parity}"]
                ids = np.flatnonzero((m % 6 == group) & ((l + m + p) % 2 == parity))
                rows = ids[ids < t.shape[0]]
                if t.shape[0] > t.shape[1] or block.shape != (len(rows), len(ids)):
                    raise ValueError("different output modes or unsupported NPZ layout")
                lookup.fill(-1)
                lookup[ids] = np.arange(len(ids))
                multiplier = 2 if group in (1, 2) else 1
                for idx, target in zip(rows, block):
                    values = np.zeros(len(ids), dtype=np.complex128)
                    for cols, data in t.row(idx):
                        if (lookup[cols] < 0).any():
                            raise ValueError("mode outside the expected symmetry sector")
                        values[lookup[cols]] = data
                    ref64 = np.asarray(target, dtype=np.complex128)
                    residual = values - ref64
                    delta += multiplier * np.vdot(residual, residual).real
                    norm += multiplier * np.vdot(ref64, ref64).real
    if not norm > 0. or not np.isfinite(norm + delta):
        raise ValueError("nonfinite data or vanishing reference")
    return {"lin": h["lin"], "lout": h["lout"], "relative_frobenius_pct": 100*np.sqrt(delta / norm)}


def table(path):
    with path.open() as stream:
        header = stream.readline()
    delimiter = "," if "," in header else None
    cols = header.strip().split(delimiter)
    data = np.loadtxt(path, skiprows=1, delimiter=delimiter, ndmin=2)
    if len(cols) != data.shape[1] or not np.isfinite(data).all():
        raise ValueError(f"{path}: inconsistent or nonfinite data")
    return dict(zip(cols, data.T))


def angular_error(fem, mbs):
    x, y = table(fem), table(mbs)
    theta = x["theta_deg"]
    angles = y.get("ScAngle", y.get("theta_deg"))
    if angles is None or theta.shape != angles.shape or not np.allclose(theta, angles, atol=1e-8, rtol=0):
        raise ValueError("angular grids differ")
    if len(np.unique(x["ka"])) != 1 or (np.diff(theta) <= 0).any():
        raise ValueError("select one size and a strictly increasing scattering grid")
    if (y["M11"] <= 0).any() or (x["M11"] <= 0).any():
        raise ValueError("M11 must be positive for the relative comparison")
    names = [name for name in x if name.startswith("M") and name in y]
    a, b = [np.column_stack([data[name] for name in names]) for data in (x, y)]
    err = 100 * np.abs(a-b) / y["M11"][:, None]
    ratio = np.abs(a/x["M11"][:, None] - b/y["M11"][:, None])
    i, j = np.unravel_index(err.argmax(), err.shape)
    result = {"ka": x["ka"][0], "points": len(theta), "elements": len(names), "max_pct": err[i, j],
              "worst_element": names[j], "theta_deg": theta[i],
              "max_normalized_difference": ratio.max(),
              "max_pct_by_element": dict(zip(names, err.max(axis=0)))}
    if theta[-1] == 180.:
        result["back_M11_pct"] = err[-1, names.index("M11")]
    if theta[0] == 0. and theta[-1] == 180.:
        # Piecewise-constant integrand inside each midpoint cell.
        edges = np.r_[0., .5*(theta[:-1]+theta[1:]), 180.]
        weight = -np.diff(np.cos(np.deg2rad(edges)))
        result["solid_angle_pct_by_element"] = dict(zip(names, 100 * (weight @ np.abs(a-b)) /
                                                       (weight @ y["M11"])))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("fem", type=Path, help="FEM .csv or _T.femt")
    cli.add_argument("mbs", type=Path, help="mueller_fullauto.dat, mueller.csv or T.npz")
    args = cli.parse_args()
    compare = coefficient_error if args.fem.suffix == ".femt" else angular_error
    print(json.dumps(compare(args.fem, args.mbs), allow_nan=False, indent=2))
