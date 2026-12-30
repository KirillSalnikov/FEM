#!/usr/bin/env python3
"""Compute the 181-angle Mueller matrices of solid ScIce columns on CUDA."""

import argparse
import csv
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
import time

# These are explicit upper limits for a visible-wavelength benchmark.
# Neither a size convergence law nor the automatic depth selection.
DEPTH = dict(zip(range(1000, 10001, 1000), (160, 224, 288, 320, 384, 448, 480, 512, 576, 640)))
LABELS = ["ka", "theta_deg"] + [f"M{i}{j}" for i in range(1, 5) for j in range(1, 5)]


def command(opt, ka, pole, prefix):
    depth = DEPTH[ka]
    state = prefix.with_suffix(".fem")
    flags = ["--restore-weak"] if getattr(opt, "restore_weak", False) else []
    if flags and pole:
        # Keep a deeper paired sample at exact backscatter even when the
        # first few shifts happen to give an unusually small difference.
        flags.extend(["--min-restored", str(min(2048, opt.limit))])
    grid = ["--theta-range", "180" if pole else "0", "180" if pole else "179",
            "--theta-points", "1" if pole else "180", "--phi-points", "1" if pole else "64"]
    if getattr(opt, "min_plans", None):
        plan = opt.min_plans / (prefix.name + "_min.csv")
        if not plan.is_file():
            raise ValueError(f"{plan}: missing minimum plan")
        with plan.open(newline="") as stream:
            data = list(csv.reader(stream))
        expected = ["theta_deg", "N_level0", "N_level1", "N_level2", "N_level3", "phi_points"]
        angles = [180] if pole else list(range(180))
        if (not data or data[0] != expected or len(data) != len(angles)+1
                or any(len(row) != 6 or float(row[0]) != angle or int(row[-1]) != (1 if pole else 64)
                       for angle, row in zip(angles, data[1:]))):
            raise ValueError(f"{plan}: different angular grid")
        grid = ["--min-plan", str(plan)]
    return [str(opt.binary.resolve()), *flags, "--ka", str(ka), "--scice-column",
            "--ri", "1.3116", "0", "--wavelength-um", ".532",
            "--fullauto", "--fast", "--precision", "mixed", "--seed", str(opt.seed),
            "--rtol", str(opt.rtol), "--max-orientations", str(opt.limit),
            "--allocation", "individual", "--lattice", "extended", "--mirror-control",
            "--depth", str(depth), "--low-depth", "10" if pole else "6",
            "--mid-depth", str(depth // 3) if pole else "20",
            "--coarse-flux", "1e-4", "--coarse-aperture", "2e-4",
            "--mid-flux", "1e-6", "--mid-aperture", "3e-6",
            "--min-flux", "1e-8", "--min-aperture", "2e-7",
            *grid,
            "--save-replicas", "--resume" if state.exists() else "--checkpoint", str(state),
            "--output", str(prefix.with_suffix(".csv"))]


def read_part(prefix, ka, pole, opt):
    meta = json.loads(prefix.with_suffix(".json").read_text())
    required = dict(ka=[ka], shape="scice-column", mu=0, caps="whole",
                    index=1.3116, wavelength_um=.532, depth_cap=DEPTH[ka],
                    seed=opt.seed, mirror_control=True, lattice="extended",
                    allocation="individual", precision="mixed", sampling="prism",
                    theta_points=1 if pole else 180, phi_points=1 if pole else 64,
                    low_depth=10 if pole else 6, mid_depth=DEPTH[ka] // 3 if pole else 20,
                    min_flux=1.e-8, min_aperture=2.e-7, cutoff=1.e-7, dimensionless=0,
                    diffraction="projected", coarse_flux=1.e-4, coarse_aperture=2.e-4,
                    mid_flux=1.e-6, mid_aperture=3.e-6)
    for key, value in required.items():
        if meta.get(key) != value:
            raise ValueError(f"{prefix}: incompatible {key}, use a separate output directory")
    if getattr(opt, "restore_weak", False) and meta["levels"] == 3:
        if not prefix.with_suffix(".fem").exists():
            raise ValueError(f"{prefix}: upgrade requires the original .fem checkpoint")
        return None
    if meta["levels"] != (4 if getattr(opt, "restore_weak", False) else 3):
        raise ValueError(f"{prefix}: incompatible number of levels, check --restore-weak")
    if pole and meta["levels"] == 4 and meta.get("max_restored_count", 0) < min(2048,opt.limit):
        return None
    if not meta["converged"] or not 0 <= meta["pointwise95"] <= opt.rtol:
        return None
    with prefix.with_suffix(".csv").open(newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != LABELS:
            raise ValueError(f"{prefix}: unexpected CSV header")
        rows = list(reader)
    angles = [180] if pole else list(range(180))
    if len(rows) != len(angles):
        raise ValueError(f"{prefix}: incomplete diagram")
    for row, theta in zip(rows, angles):
        values = list(map(float, row))
        if (len(values) != len(LABELS) or values[:2] != [ka, theta]
                or not all(map(math.isfinite, values)) or values[2] <= 0):
            raise ValueError(f"{prefix}: invalid row at {theta} degrees")
    return meta, rows


def compute(opt, ka, pole):
    prefix = opt.output / f"{ka}_{'back' if pole else 'bulk'}"
    cmd = command(opt, ka, pole, prefix)
    if opt.dry_run:
        print(shlex.join(cmd))
        return
    report = prefix.with_suffix(".json")
    if report.is_file() and prefix.with_suffix(".csv").is_file():
        saved = read_part(prefix, ka, pole, opt)
        if saved and getattr(opt, "min_plans", None) and not prefix.with_suffix(".fem").is_file():
            raise ValueError(f"{prefix}: refinement requires the original .fem checkpoint")
        if saved and not getattr(opt, "min_plans", None):
            print(f"{prefix}: using completed part", flush=True)
            return saved
    start = time.monotonic()
    print(shlex.join(cmd), flush=True)
    job = subprocess.run(cmd, stdout=subprocess.PIPE, text=True)
    elapsed = time.monotonic() - start
    if job.returncode not in (0, 3):
        raise RuntimeError(f"{prefix}: FEM returned {job.returncode}")
    result = json.loads(job.stdout)
    result["last_process_seconds"] = elapsed
    tmp = report.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(report)
    if job.returncode == 3:
        raise RuntimeError(f"{prefix}: tolerance not reached, increase --max-orientations and rerun")
    saved = read_part(prefix, ka, pole, opt)
    if not saved:
        raise RuntimeError(f"{prefix}: tolerance not reached")
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path(__file__).resolve().parents[1] / "bin/fem_cuda")
    parser.add_argument("--output", type=Path, default=Path("results/scice"))
    parser.add_argument("--ka", nargs="+", type=int, choices=DEPTH, default=list(DEPTH))
    parser.add_argument("--seed", type=int, default=373)
    parser.add_argument("--rtol", type=float, default=.009)
    parser.add_argument("--max-orientations", dest="limit", type=int, default=33554432)
    parser.add_argument("--restore-weak", action="store_true",
                        help="correct flux and aperture screening, upgrading existing checkpoints in place")
    parser.add_argument("--min-plans", type=Path, help="directory with lower bounds from verify_scice.py")
    parser.add_argument("--dry-run", action="store_true", help="print both commands without starting FEM")
    opt = parser.parse_args()
    if opt.min_plans and not opt.restore_weak:
        parser.error("--min-plans requires --restore-weak")
    if not 0 < opt.rtol < 1:
        parser.error("--rtol must be a positive fraction less than 1")
    if not 16 <= opt.limit <= 67108864 or opt.limit & (opt.limit - 1):
        parser.error("--max-orientations must be a power of two from 16 to 67108864")
    if not 0 <= opt.seed <= 2147483647:
        parser.error("--seed must be an integer from 0 to 2147483647")
    if not opt.dry_run:
        opt.output.mkdir(parents=True, exist_ok=True)
    for ka in dict.fromkeys(opt.ka):
        back = compute(opt, ka, True)
        bulk = compute(opt, ka, False)
        if opt.dry_run:
            continue
        path = opt.output / f"{ka}.csv"
        tmp = path.with_suffix(".csv.tmp")
        with tmp.open("w", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows([LABELS] + bulk[1] + back[1])
        tmp.replace(path)
        peak = max(bulk[0]["pointwise95"], back[0]["pointwise95"])
        print(f"{path}: 181 angles, maximum pointwise 95% half-width {peak:.3%}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as err:
        sys.exit(str(err))
