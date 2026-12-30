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
    # The native geometry flags following --optics override the legacy
    # positional dimensions. Both calculations use the volume radius.
    cmd = [args.worker, "--trace-cutoff-jones", "1e-7"]
    if keep:
        cmd += ["--keep-fragments"]
    cmd += ["1", ".7", "1.3116", ".532", str(args.depth), "0", "--optics", str(args.kappa), str(args.absorption_points),
            "--k-eq", str(ka)]
    if args.scice_column:
        cmd += ["--particle", "1", "1", str(args.aspect)]
    elif args.native:
        cmd += args.native
    else:
        cmd += ["--particle-file", args.particle_file]
    buffer = b"".join(detectors(*pair) for pair in poses)
    result = subprocess.run(cmd, input=buffer, stdout=subprocess.PIPE,
                            env=dict(os.environ, PO_CPU_INPUTS="1"), check=True)
    return np.frombuffer(result.stdout, dtype=np.complex128).reshape(len(poses), 181, 4)


def fem(args, ka, poses):
    fields = []
    geometry = (["--scice-column", "--caps", "whole"] if args.scice_column else
                ["--particle-file", args.particle_file, "--shadow", args.shadow])
    if args.native:
        geometry = list(args.native)
        if args.bullet_rosette:
            geometry += ["--shadow", args.shadow]
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "matrix.csv"
        for beta, gamma in poses:
            cmd = [args.fem, *geometry, "--ka", str(ka),
                   "--ri", "1.3116", str(args.kappa), "--wavelength-um", ".532", "--jones",
                   "--beta", str(np.rad2deg(beta)), "--gamma", str(np.rad2deg(gamma)),
                   "--theta-points", "181", "--depth", str(args.depth), "--cutoff", "1e-7",
                   "--diffraction", "projected", "--absorption", args.absorption, "--min-flux", str(args.min_flux),
                   "--min-aperture", str(args.min_aperture), "--precision", "double", "--output", path]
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
    def relative(selection):
        norm = np.linalg.norm(y[:, selection])
        if norm == 0:
            return None
        return 100 * np.linalg.norm(x[:, selection] - y[:, selection]) / norm

    # A narrow forward peak can dominate the ordinary norm. At each
    # angle also sum the squared differences over the same incident grid.
    reference = np.linalg.norm(y, axis=(0, 2))
    valid = np.flatnonzero(reference > 0)
    error = 100 * np.linalg.norm(x - y, axis=(0, 2))[valid] / reference[valid]
    i = np.argmax(error)
    return {"median_pct": np.median(ratios), "max_pct": ratios[worst],
            "worst_beta_gamma_deg": np.rad2deg(poses[worst]).tolist(),
            "angles_with_reference": int(len(valid)), "angle_max_pct": error[i],
            "worst_theta_deg": int(valid[i]), "forward_pct": relative(0),
            "side_pct": relative(slice(1, 180)), "back_pct": relative(180)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fem", type=Path, default=Path("bin/fem_cpu"))
    parser.add_argument("--worker", type=Path, required=True, help="MBS-fast experiments/po_tmatrix/po_jones")
    geom = parser.add_mutually_exclusive_group(required=True)
    geom.add_argument("--particle-file", type=Path)
    geom.add_argument("--scice-column", action="store_true", help="solid ScIce column at 0.532 um")
    geom.add_argument("--bullet-rosette", type=float, nargs="+", metavar="LENGTH",
                      help="native six-bullet rosette, H D [CAP] in um")
    geom.add_argument("--hollow", type=float, nargs=3, metavar=("H", "D", "MU"),
                      help="native hollow column, relative depth MU in (0,1)")
    parser.add_argument("--rosette-joined", action="store_true", help="join the six tips at the origin")
    parser.add_argument("--shadow", choices=["silhouette", "convex-hull"], default="convex-hull")
    parser.add_argument("--ka", type=float, nargs="+", default=[40., 200., 1000., 10000.])
    parser.add_argument("--count", type=int, default=48)
    parser.add_argument("--min-flux", type=float, default=0., help="optional FEM throughput cutoff")
    parser.add_argument("--min-aperture", type=float, default=0., help="optional FEM exit-patch cutoff")
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--kappa", type=float, default=0., help="nonnegative extinction index")
    parser.add_argument("--absorption", choices=("integrated", "centroid"), default="integrated")
    parser.add_argument("--absorption-points", type=int, default=1, help="MBS-fast path-length samples (-1 for all vertices)")
    args = parser.parse_args()
    if args.count < 1 or args.depth < 1 or any(not 0 < k < np.inf for k in args.ka):
        parser.error("positive size, number of directions and depth required")
    if not all(0 <= v < np.inf for v in (args.min_flux, args.min_aperture)):
        parser.error("nonnegative finite screening thresholds required")
    args.native = None
    if args.rosette_joined and not args.bullet_rosette:
        parser.error("--rosette-joined requires --bullet-rosette")
    if args.bullet_rosette:
        dims = args.bullet_rosette
        if len(dims) not in (2, 3) or not all(0 < x < np.inf for x in dims):
            parser.error("expected H D [CAP] with positive lengths")
        args.native = ["--particle", "3", *map(str, dims)]
        if args.rosette_joined:
            args.native += ["--rosette-joined"]
    if args.hollow:
        h, d, mu = args.hollow
        if not (0 < h < np.inf and 0 < d < np.inf and 0 < mu < 1):
            parser.error("positive dimensions and a cavity depth in (0,1) required")
        args.native = ["--particle", "10", str(h), str(d), str(np.rad2deg(np.arctan2(h * mu, d)))]
    if not (0 <= args.kappa < np.inf) or (not args.kappa and args.absorption == "centroid"):
        parser.error("nonnegative extinction index required, positive in centroid mode")
    if args.absorption_points != -1 and not 1 <= args.absorption_points < 2**31:
        parser.error("use -1 for all vertices, 1 for the centroid, or a positive point count")
    poses = [angles(i, args.count) for i in range(args.count)]
    for k in args.ka:
        if args.scice_column:
            plan = subprocess.check_output([args.fem, "--scice-column", "--ka", str(k),
                                           "--wavelength-um", ".532", "--tmatrix", "--dry-run"], text=True)
            args.aspect = json.loads(plan)["D_over_H"]
            geometry = {"shape": "scice-column", "D_over_H": args.aspect}
        elif args.bullet_rosette:
            geometry = {"shape": "bullet-rosette", "dimensions": args.bullet_rosette,
                        "joined": args.rosette_joined, "shadow": args.shadow}
        elif args.hollow:
            geometry = {"shape": "hollow", "dimensions_mu": args.hollow}
        else:
            geometry = {"file": str(args.particle_file), "shadow": args.shadow}
        x = fem(args, k, poses)
        report = {**geometry, "ka": k, "depth": args.depth, "count": len(poses),
                  "kappa": args.kappa, "absorption": args.absorption,
                  "absorption_points": args.absorption_points, "min_flux": args.min_flux, "min_aperture": args.min_aperture,
                  "default": delta(x, mbs(args, k, poses, False), poses),
                  "keep_fragments": delta(x, mbs(args, k, poses, True), poses)}
        print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
