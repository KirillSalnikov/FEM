#!/usr/bin/env python3
"""Compare backscatter fields on common, importance-weighted ScIce incidences in FP64."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from scice_columns import DEPTH


def probe(opt, k, mode):
    cmd = [opt.probe, str(k), str(DEPTH[k]), str(opt.samples), str(opt.seed), mode]
    buf = subprocess.check_output(cmd, env=dict(os.environ, OMP_NUM_THREADS=str(opt.jobs)))
    poses = np.frombuffer(buf, dtype=np.float64).reshape(8*opt.samples, 11)
    if not np.isfinite(poses).all() or (poses[:, 2] <= 0).any():
        raise ValueError("invalid FEM fields or weights")
    fields = np.ascontiguousarray(poses[:, 3:]).view(np.complex128)
    return poses[:, :3], fields


def mbs(opt, k, poses):
    t, p = poses[:, 0], poses[:, 1]
    d = np.column_stack((np.sin(t)*np.cos(p), np.sin(t)*np.sin(p), np.cos(t)))
    axis = np.column_stack((-np.sin(p), np.cos(p), np.zeros_like(p)))
    buf = np.column_stack((t, p, np.ones_like(p), -d, axis))
    a = .532*k/(2*np.pi)
    b = 32*np.pi*a**3/(9*np.sqrt(3.))
    h = np.sqrt(b)/6.96
    ratio = .7 if b < (.7**2)*100**3 else 6.96/np.sqrt(h)
    cmd = [opt.worker, "--trace-cutoff-jones", "1e-7", "1", ".7", "1.3116", ".532",
           str(DEPTH[k]), "0", "--optics", "0.0", "1", "--k-eq", str(k),
           "--particle", "1", "1", str(ratio)]

    def run(rows):
        out = subprocess.check_output(cmd, input=rows.tobytes(),
                                      env=dict(os.environ, PO_CPU_INPUTS="1", OMP_NUM_THREADS="1"))
        return np.frombuffer(out, dtype=np.complex128).reshape(len(rows), 4)

    with ThreadPoolExecutor(max_workers=opt.jobs) as pool:
        return np.vstack(list(pool.map(run, np.array_split(buf, min(len(buf), opt.jobs*4)))))


def mueller(jones):
    # At theta=pi spin averaging gives M22=(M22'-M33')/2.
    a, b, c, d = jones.T
    aa, bb, cc, dd = (abs(u)**2 for u in (a, b, c, d))
    ad, bc = (a*d.conj()).real, (b*c.conj()).real
    return np.column_stack((.5*(aa + bb + cc + dd),
                            .25*(aa - bb - cc + dd) - .5*(ad + bc), ad - bc))


def compare(fem, ref, weight):
    intensity = (mueller(ref)[:, 0]*weight).mean()
    if not np.isfinite(intensity) or intensity <= 0.:
        raise ValueError("invalid MBS-fast backscatter intensity")
    residual = (mueller(fem) - mueller(ref))*weight[:, None]
    shifts = residual.reshape(-1, 8, 3).mean(0)*(100./intensity)
    relative = np.sum(abs(fem-ref)**2*weight[:, None])/np.sum(abs(ref)**2*weight[:, None])
    return {"field_l2_pct": float(100*np.sqrt(relative)),
            "delta_pct": shifts.mean(0).tolist(),
            "paired95_pct": (2.3646242516*shifts.std(0, ddof=1)/np.sqrt(8)).tolist()}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--probe", type=Path, default=Path("bin/pole_jones"))
    cli.add_argument("--worker", type=Path, required=True, help="MBS-fast po_jones")
    cli.add_argument("--ka", type=int, nargs="+", choices=DEPTH, required=True)
    cli.add_argument("--samples", type=int, default=128, help="samples per shift")
    cli.add_argument("--seed", type=int, default=373)
    cli.add_argument("--jobs", type=int, default=4)
    opt = cli.parse_args()
    if not 0 <= opt.seed <= 2147483647:
        cli.error("--seed must be an integer from 0 to 2147483647")
    if not 1 <= opt.jobs <= 256:
        cli.error("--jobs must be between 1 and 256")
    if opt.samples < 1 or opt.samples > 1048576 or opt.samples & (opt.samples - 1):
        cli.error("--samples must be a power of two from 1 to 1048576")
    for k in opt.ka:
        poses, raw = probe(opt, k, "raw")
        repeat, filtered = probe(opt, k, "screened")
        if not np.array_equal(poses, repeat):
            raise ValueError("the two FEM runs use different poses")
        ref = mbs(opt, k, poses)
        report = {"ka": k, "seed": opt.seed, "depth": DEPTH[k], "samples": len(raw),
                  "elements": ["M11", "M22", "M44"], "raw": compare(raw, ref, poses[:, 2]),
                  "screened": compare(filtered, ref, poses[:, 2])}
        print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
