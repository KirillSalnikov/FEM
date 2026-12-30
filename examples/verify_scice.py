#!/usr/bin/env python3
"""Combine two independent ScIce series with eight shifts each."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scice_columns import DEPTH, LABELS, read_part

OFFSETS = np.array([11, 23, 37, 53, 71, 89, 107, 131])
T7 = 2.3646242516
CHECKS = ["ka", "theta_deg", "delta_M11_pct", "delta_max_pct", "scaled95_pct",
          "ratio95_pct", *[name + "_pct" for name in LABELS[2:]], "delta_ratio_max_pct"]


def load(root, ka, pole, tol):
    prefix = root / f"{ka}_{'back' if pole else 'bulk'}"
    seed = json.loads(prefix.with_suffix(".json").read_text())["seed"]
    flags = SimpleNamespace(seed=seed, rtol=tol, limit=2048, restore_weak=True)
    data = read_part(prefix, ka, pole, flags)
    if not data:
        raise ValueError(f"{prefix}: expected a converged four-level run")
    meta, table = data
    values = np.asarray(table, dtype=float)
    src = root / (prefix.name + "_replicas.csv")
    with src.open() as stream:
        header = stream.readline().strip().split(",")
    if header != ["seed", *LABELS[1:]]:
        raise ValueError(f"{src}: missing replica labels")
    rows = np.loadtxt(src, delimiter=",", skiprows=1, ndmin=2)
    if rows.shape != (len(table) * 8, 18) or not np.isfinite(rows).all():
        raise ValueError(f"{src}: incomplete or nonfinite replicas")
    x = rows.reshape(len(table), 8, 18)
    if (not np.all(x[:, :, 0] == seed + OFFSETS) or not np.all(x[:, :, 1] == values[:, 1:2])
            or not np.allclose(x[:, :, 2:].mean(1), values[:, 2:], rtol=0,
                               atol=values[:, 2:3]*1.e-11)):
        raise ValueError(f"{src}: seeds, angles or average do not match the saved table")
    return meta, values[:, :2], x[:, :, 2:]


def pool(a, b):
    # The two grids can have different numbers of orientations per seed.
    # Average the groups with equal weights set before inspecting them.
    u, v = a.mean(1), b.mean(1)
    m = .5 * (u + v)
    if (m[:, 0] <= 0.).any():
        raise ValueError("nonpositive average intensity")

    def interval(x, y):
        # Standard error of half the sum of two independent sample means.
        # The conservative t multiplier uses the smaller group df (7).
        std = .5 * np.sqrt((x.var(axis=1, ddof=1) + y.var(axis=1, ddof=1))/8)
        return 100 * T7 * std / m[:, :1]

    ratio = (m/m[:, :1])[:, None, :]
    scaled = interval(a, b)
    relative = interval(a - ratio*a[:, :, :1], b - ratio*b[:, :, :1])
    delta = 100 * abs(u - v) / m[:, :1]
    if (u[:, 0] <= 0.).any() or (v[:, 0] <= 0.).any():
        raise ValueError("nonpositive group intensity")
    ratio_difference = 100.*abs(u/u[:, :1] - v/v[:, :1]).max(1)
    result = np.column_stack((delta[:, 0], delta.max(1), scaled.max(1), relative.max(1),
                              delta, ratio_difference))
    if not np.isfinite(result).all():
        raise ValueError("nonfinite summary")
    return m, result


def floors(src, dest, ka, pole, theta, selected, maximum):
    """Raise all levels of both grids by the same factor on selected angles."""
    prefix = f"{ka}_{'back' if pole else 'bulk'}"
    plan = src / (prefix + "_plan.csv")
    columns = ["theta_deg", "N_level0", "N_level1", "N_level2", "N_level3", "phi_points"]
    with plan.open() as stream:
        if stream.readline().strip().split(",") != columns:
            raise ValueError(f"{plan}: unexpected columns")
    data = np.loadtxt(plan, delimiter=",", skiprows=1, ndmin=2)
    if (data.shape != (len(theta), 6) or not np.isfinite(data).all()
            or not np.array_equal(data[:, 0], theta)
            or not np.equal(data, np.floor(data)).all() or not (data[:, 1:] > 0).all()
            or (data[:, 1:5] > maximum).any() or (data[:, 5] != (1 if pole else 64)).any()
            or (np.diff(data[:, 1:5], axis=1) > 0).any()):
        raise ValueError(f"{plan}: invalid counts, different grid or cap too small")
    data = data.astype(np.int64)
    if (data[:, 1:5] & (data[:, 1:5] - 1)).any():
        raise ValueError(f"{plan}: expected powers of two")
    data[selected, 1:5] = np.minimum(maximum, data[selected, 1:5]*4)
    dest.mkdir(parents=True, exist_ok=True)
    write(dest / (prefix + "_min.csv"), columns, data)


def compare(first, second, ka, tol, plans=None, threshold=.8, maximum=33554432):
    blocks, checks = [], []
    tags = None
    for pole in (False, True):
        m, p, a = load(first, ka, pole, tol)
        n, q, b = load(second, ka, pole, tol)
        seeds = (m["seed"], n["seed"])
        if tags is not None and tags != seeds:
            raise ValueError("bulk and backscatter belong to different runs")
        tags = seeds
        if not np.array_equal(p, q) or np.intersect1d(seeds[0]+OFFSETS, seeds[1]+OFFSETS).size:
            raise ValueError("different grids or overlapping random shifts")
        for key in ("height_um", "diameter_um", "cosine_range", "gamma_range_deg", "mirror"):
            if m[key] != n[key]:
                raise ValueError("different " + key)
        average, diagnostics = pool(a, b)
        if plans is not None:
            selected = np.maximum(diagnostics[:, 1], diagnostics[:, -1]) > threshold
            for src, seed in zip((first, second), seeds):
                floors(src, plans/f"min_{seed}", ka, pole, p[:, 1], selected, maximum)
            print(f"ka={ka} requested additional work at {p[selected, 1].astype(int).tolist()} degrees")
        blocks.append(np.column_stack((p, average)))
        checks.append(np.column_stack((p, diagnostics)))
    return np.vstack(blocks), np.vstack(checks)


def write(dest, columns, rows):
    tmp = dest.with_suffix(".tmp")
    np.savetxt(tmp, rows, header=",".join(columns), comments="", delimiter=",", fmt="%.16g")
    tmp.replace(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ka", type=int, nargs="+", choices=DEPTH, default=list(DEPTH))
    parser.add_argument("--limit-pct", type=float, default=1.)
    parser.add_argument("--refine-above", type=float, metavar="PCT",
                        help="also save 4x minimum plans above this discrepancy in percent")
    parser.add_argument("--max-orientations", type=int, default=33554432)
    opt = parser.parse_args()
    if opt.refine_above is not None and not 0 < opt.refine_above <= opt.limit_pct:
        parser.error("--refine-above must be positive and no greater than --limit-pct")
    n = opt.max_orientations
    if n < 2048 or n > 67108864 or n & (n-1):
        parser.error("the refinement cap must be a power of two from 2048 to 67108864")
    if not 0 < opt.limit_pct < 100:
        parser.error("limit must be positive and smaller than 100 percent")
    opt.output.mkdir(parents=True, exist_ok=True)
    if any(opt.output.samefile(src) for src in (opt.first, opt.second)):
        parser.error("use an output directory separate from the two input series")
    passed = True
    reports = []
    for ka in sorted(set(opt.ka)):
        plans = opt.output if opt.refine_above is not None else None
        values, stats = compare(opt.first, opt.second, ka, opt.limit_pct/100,
                                plans, opt.refine_above, opt.max_orientations)
        write(opt.output / f"{ka}.csv", LABELS, values)
        write(opt.output / f"{ka}_checks.csv", CHECKS, stats)
        j = stats[:, 3].argmax()
        delta, ci = stats[j, 3], stats[:, 4:6].max()
        ratio = stats[:, -1].max()
        passed &= bool(max(delta, ci, ratio) <= opt.limit_pct)
        print(f"ka={ka} max difference={delta:.5f}% at {stats[j, 1]:g} deg, "
              f"max ratio difference={ratio:.5f} pp, max pointwise half-width={ci:.5f}%")
        reports.append(values)
    write(opt.output / "series.csv", LABELS, np.vstack(reports))
    if not passed:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
