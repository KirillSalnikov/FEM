#!/usr/bin/env python3
"""Compare a single FEM diagram or transition matrix to MBS-fast. No rescaling."""

import argparse
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from read_femt import Matrix


def reference_rows(archive, name, rows, width, budget=1048576):
    """Stream C-order NPZ rows, including when a full C1 block spans gigabytes."""
    with archive.open(name + ".npy") as stream:
        version = np.lib.format.read_magic(stream)
        readers = {(1, 0): np.lib.format.read_array_header_1_0,
                   (2, 0): np.lib.format.read_array_header_2_0}
        if version not in readers:
            raise ValueError(f"{name}: unsupported NPY version")
        shape, fortran, dtype = readers[version](stream)
        if shape != (rows, width) or dtype.kind != "c" or dtype.itemsize not in (8, 16):
            raise ValueError(f"{name}: different mode counts or noncomplex sector")
        if fortran and rows and width:
            # Standard MBS-fast output is row-major. An independently
            # repacked NPZ may instead store each column contiguously.
            with tempfile.TemporaryFile() as backing:
                shutil.copyfileobj(stream, backing, length=4 << 20)
                if backing.tell() != rows * width * dtype.itemsize:
                    raise ValueError(f"{name}: wrong coefficient count")
                a = np.memmap(backing, dtype, "r", shape=shape, order="F")
                step = max(1, budget // width)
                for i in range(0, rows, step):
                    yield i, np.array(a[i:i+step], dtype=np.complex128, copy=True, order="C")
            return
        if rows and width:
            step = max(1, budget // width)
            for i in range(0, rows, step):
                n = min(step, rows - i)
                raw = stream.read(n * width * dtype.itemsize)
                a = np.frombuffer(raw, dtype=dtype).reshape(n, width)
                yield i, a.astype(np.complex128, copy=True)
        if stream.read(1):
            raise ValueError(f"{name}: unexpected data after last row")


def coefficient_error(fem, mbs):
    """Compare equal orders by rows, restoring the multiplicity of mirror sectors."""
    t = Matrix(fem)
    h = t.info
    if t.shape[0] > t.shape[1]:
        raise ValueError("MBS-fast reference needs lout <= lin")
    delta = norm = 0.
    with np.load(mbs, allow_pickle=False) as ref:
        if not np.array_equal(ref["modes"].T, t.in_modes):
            raise ValueError("different input modes")
        names = set(ref.files) - {"modes"}
    if names == {"s0p0"}:
        # The file geometry path of MBS-fast stores all rows. FEM may use
        # any verified subgroup. Count even entries forbidden in FEM.
        groups, parities, symmetry = 1, 1, "C1"
    elif names == {f"s{k}p0" for k in range(4)}:
        groups, parities, symmetry = 4, 1, "C6v"
    elif names == {f"s{k}p{p}" for k in range(4) for p in (0, 1)}:
        groups, parities, symmetry = 4, 2, "D6h"
    else:
        raise ValueError("expected standard C1, C6v or D6h MBS-fast NPZ sectors")
    if groups > 1 and (h["rotations"] != 6 or not h["vertical"] or
                       bool(h["horizontal"]) != (parities == 2)):
        raise ValueError("incompatible FEM and MBS-fast symmetry sectors")
    l, m, p = t.in_modes.T
    lookup = np.empty(t.shape[1], dtype=int)
    with zipfile.ZipFile(mbs) as archive:
        for group in range(groups):
            for parity in range(parities):
                ids = np.flatnonzero((m % (6 if groups > 1 else 1) == group)
                                     & ((l + m + p) % parities == parity))
                rows = ids[ids < t.shape[0]]
                lookup.fill(-1)
                lookup[ids] = np.arange(len(ids))
                multiplier = 2 if group in (1, 2) else 1
                name = f"s{group}p{parity}"
                for start, reference in reference_rows(archive, name, len(rows), len(ids)):
                    norm += multiplier * np.vdot(reference, reference).real
                    subset = rows[start:start+len(reference)]
                    seen = np.zeros(len(subset), dtype=bool)
                    for selected, cols, values in t.panels(subset):
                        positions = lookup[cols]
                        if ((groups > 1 and len(cols) != len(ids)) or (positions < 0).any()
                                or len(np.unique(positions)) != len(cols) or seen[selected].any()):
                            raise ValueError("incompatible or duplicate symmetry entries")
                        reference[np.ix_(selected, positions)] -= values
                        seen[selected] = True
                    if groups > 1 and not seen.all():
                        raise ValueError("incomplete symmetry sector")
                    delta += multiplier * np.vdot(reference, reference).real
    if not norm > 0. or not np.isfinite(norm + delta):
        raise ValueError("nonfinite data or vanishing reference")
    return {"lin": h["lin"], "lout": h["lout"], "reference_group": symmetry,
            "relative_frobenius_pct": 100*np.sqrt(delta / norm)}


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
