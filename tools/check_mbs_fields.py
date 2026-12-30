#!/usr/bin/env python3
"""Compare complex Jones fields with the optional MBS-fast po_jones worker."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def angles(j, count):
    beta = np.arccos(1. - 2. * (j + .33) / count)
    gamma = np.deg2rad((137.50776405 * j + 7.61) % 360.)
    return beta, gamma


def detectors(beta, gamma):
    # The worker wants propagation direction, then outgoing directions
    # and their s-polarization axes, all given in the particle frame.
    t, p = np.pi - beta, -gamma
    d = np.array([np.sin(t)*np.cos(p), np.sin(t)*np.sin(p), np.cos(t)])
    x = np.array([np.cos(t)*np.cos(p), np.cos(t)*np.sin(p), -np.sin(t)])
    y = np.array([-np.sin(p), np.cos(p), 0.])
    theta = np.deg2rad(np.arange(181))[:, None]
    out = np.cos(theta) * d + np.sin(theta) * x
    grid = np.column_stack((out, np.broadcast_to(y, out.shape)))
    return np.array([t, p, len(out)]).tobytes() + grid.tobytes()


def mbs(args, ka, poses, keep):
    # The --k-eq and --particle-file arguments override the two positional
    # dimensions in the legacy worker protocol. Nothing is fitted to FEM.
    cmd = [args.worker, "--trace-cutoff-jones", "1e-7"]
    if keep:
        cmd += ["--keep-fragments"]
    cmd += ["1", ".7", "1.3116", ".532", str(args.depth), "0", "--optics", "0.0", "1",
            "--k-eq", str(ka), "--particle-file", args.particle_file]
    buffer = b"".join(detectors(*pair) for pair in poses)
    result = subprocess.run(cmd, input=buffer, stdout=subprocess.PIPE,
                            env=dict(os.environ, PO_CPU_INPUTS="1"), check=True)
    return np.frombuffer(result.stdout, dtype=np.complex128).reshape(len(poses), 181, 4)


def fem(args, ka, poses):
    fields = []
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "matrix.csv"
        for beta, gamma in poses:
            cmd = [args.fem, "--particle-file", args.particle_file, "--ka", str(ka),
                   "--ri", "1.3116", "0", "--wavelength-um", ".532", "--jones",
                   "--beta", str(np.rad2deg(beta)), "--gamma", str(np.rad2deg(gamma)),
                   "--theta-points", "181", "--depth", str(args.depth), "--cutoff", "1e-7",
                   "--diffraction", "projected", "--shadow", args.shadow,
                   "--precision", "double", "--output", path]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode:
                raise RuntimeError(proc.stderr)
            row = np.loadtxt(path.with_name("matrix_jones.csv"), delimiter=",", skiprows=1)
            if not np.array_equal(row[:, 1], np.arange(181)) or not np.all(row[:, 0] == ka):
                raise ValueError("unexpected FEM grid")
            fields.append(np.ascontiguousarray(row[:, 2:]).view(np.complex128))
    return np.stack(fields)


def delta(x, y, poses):
    scale = np.linalg.norm(y, axis=(1, 2))
    if not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(scale <= 0):
        raise ValueError("nonfinite field or vanishing denominator")
    ratios = 100 * np.linalg.norm(x - y, axis=(1, 2)) / scale
    worst = np.argmax(ratios)
    return {"median_pct": np.median(ratios), "max_pct": ratios[worst],
            "worst_beta_gamma_deg": np.rad2deg(poses[worst]).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fem", type=Path, default=Path("bin/fem_cpu"))
    parser.add_argument("--worker", type=Path, required=True, help="MBS-fast experiments/po_tmatrix/po_jones")
    parser.add_argument("--particle-file", type=Path, required=True)
    parser.add_argument("--shadow", choices=["silhouette", "convex-hull"], default="convex-hull")
    parser.add_argument("--ka", type=float, nargs="+", default=[40., 200., 1000., 10000.])
    parser.add_argument("--count", type=int, default=48)
    parser.add_argument("--depth", type=int, default=8)
    args = parser.parse_args()
    if args.count < 1 or args.depth < 1 or any(not 0 < k < np.inf for k in args.ka):
        parser.error("positive size, number of directions and depth required")
    poses = [angles(i, args.count) for i in range(args.count)]
    for k in args.ka:
        x = fem(args, k, poses)
        report = {"file": str(args.particle_file), "ka": k, "depth": args.depth, "count": len(poses),
                  "shadow": args.shadow, "default": delta(x, mbs(args, k, poses, False), poses),
                  "keep_fragments": delta(x, mbs(args, k, poses, True), poses)}
        print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
