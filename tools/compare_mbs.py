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
                seen = 0
                for selected, cols, values in t.panels(rows):
                    positions = lookup[cols]
                    if (len(cols) != len(ids) or (positions < 0).any() or
                            len(np.unique(positions)) != len(cols)):
                        raise ValueError("invalid symmetry sector")
                    ref64 = np.asarray(block[selected[:, None], positions], dtype=np.complex128)
                    residual = values - ref64
                    delta += multiplier * np.vdot(residual, residual).real
                    norm += multiplier * np.vdot(ref64, ref64).real
                    seen += len(selected)
                if seen != len(rows):
                    raise ValueError("incomplete symmetry sector")
    if not norm > 0. or not np.isfinite(norm + delta):
        raise ValueError("nonfinite data or vanishing reference")
    return {"lin": h["lin"], "lout": h["lout"], "relative_frobenius_pct": 100*np.sqrt(delta / norm)}


def table(path):
    with path.open() as stream:
        header = stream.readline()
    delimiter = "," if "," in header else None
    cols = header.strip().split(delimiter)
    data = np.loadtxt(path, skiprows=1, delimiter=delimiter, ndmin=2)
    if (len(cols) != len(set(cols)) or len(cols) != data.shape[1] or not len(data)
            or not np.isfinite(data).all()):
        raise ValueError(f"{path}: inconsistent or nonfinite data")
    return dict(zip(cols, data.T))


def angular_error(fem, mbs, tolerance=1., errors=None):
    x, y = table(fem), table(mbs)
    theta = x["theta_deg"]
    angles = y.get("ScAngle", y.get("theta_deg"))
    if angles is None or theta.shape != angles.shape or not np.allclose(theta, angles, atol=1e-8, rtol=0):
        raise ValueError("angular grids differ")
    if len(np.unique(x["ka"])) != 1 or (np.diff(theta) <= 0).any():
        raise ValueError("select one size and a strictly increasing scattering grid")
    if theta[0] < 0 or theta[-1] > 180:
        raise ValueError("scattering angles must be between 0 and 180 degrees")
    if "ka" in y and not np.allclose(x["ka"], y["ka"], rtol=1.e-12, atol=0):
        raise ValueError("different size parameters")
    if not np.isfinite(tolerance) or tolerance <= 0.:
        raise ValueError("tolerance in percent must be positive and finite")
    if (y["M11"] <= 0).any() or (x["M11"] <= 0).any():
        raise ValueError("M11 must be positive for the relative comparison")
    names = [f"M{i}{j}" for i in range(1, 5) for j in range(1, 5)
             if f"M{i}{j}" in x and f"M{i}{j}" in y]
    a, b = [np.column_stack([data[name] for name in names]) for data in (x, y)]
    err = 100 * np.abs(a-b) / y["M11"][:, None]
    ratio = np.abs(a/x["M11"][:, None] - b/y["M11"][:, None])
    i, j = np.unravel_index(err.argmax(), err.shape)
    if errors is not None:
        errors = Path(errors)
        if errors.exists() and any(errors.samefile(path) for path in (fem, mbs)):
            raise ValueError("the error table cannot replace a source matrix")
        header = ["theta_deg", *[name + "_pct" for name in names],
                  *[name + "_ratio_abs" for name in names]]
        errors.parent.mkdir(exist_ok=True, parents=True)
        np.savetxt(errors, np.column_stack((theta, err, ratio)), fmt="%.16g",
                   delimiter=",", header=",".join(header), comments="")
    result = {"ka": x["ka"][0], "points": len(theta), "elements": len(names), "max_pct": err[i, j],
              "worst_element": names[j], "theta_deg": theta[i],
              "tolerance_pct": tolerance, "angles_passing": int((err.max(axis=1) <= tolerance).sum()),
              "median_angle_max_pct": np.median(err.max(axis=1)),
              "theta_at_max_by_element": dict(zip(names, theta[err.argmax(axis=0)])),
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
    cli.add_argument("--limit-pct", type=float,
                     help="exit 3 if any common Mueller element exceeds this percentage of MBS M11")
    cli.add_argument("--errors", type=Path,
                     help="write angle-by-angle errors and absolute differences of normalized elements")
    args = cli.parse_args()
    if args.fem.suffix == ".femt":
        if args.limit_pct is not None or args.errors is not None:
            cli.error("--limit-pct and --errors require a pair of angular tables")
        result = coefficient_error(args.fem, args.mbs)
    else:
        limit = args.limit_pct if args.limit_pct is not None else 1.
        result = angular_error(args.fem, args.mbs, limit, args.errors)
    print(json.dumps(result, allow_nan=False, indent=2))
    if args.limit_pct is not None and result["angles_passing"] < result["points"]:
        raise SystemExit(3)
