#!/usr/bin/env python3
"""Paired native/return-guided depth checks of a hollow column."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import subprocess
import tempfile


def cases():
    for i in range(1, 17):
        yield "single", 64, 128, 1727 + i*39119, [179], 37, "38,56"
    for i in range(1, 5):
        yield "cone", 512, 512, 8213 + i*11299, [175, 179, 180], 30, "32,34,36,37,38,39,40,64"


def measure(exe, folder, case, proposal):
    name, main, count, seed, angles, depth, checks = case
    out = folder / "test.csv"
    grid = folder / "grid.plan"
    grid.write_text("theta_deg,N_level0,N_level1,phi_points\n" +
                    "".join(f"{angle},{main},{main},32\n" for angle in angles))
    cmd = [str(exe), "--ka", "1000", "--diameter", ".7", "--mu", ".8", "--ri", "1.3116", "0",
           "--wavelength-um", ".532", "--min-flux", "1e-7", "--min-aperture", "1e-6",
           "--cutoff", "1e-7", "--depth", str(depth), "--orientation-plan", str(grid),
           "--seed", str(seed), "--depth-check", checks, "--depth-sampling", proposal,
           "--depth-samples", str(count), "--depth-rtol", ".01", "--output", str(out)]
    if not exe.name.endswith("_cpu"):
        cmd += ["--precision", "mixed", "--batch", "128"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode not in (0, 4):
        raise RuntimeError(result.stderr)
    info = json.loads(result.stdout)
    with (folder / "test_depth.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    jump = next(p for p in rows if p["from_depth"] == "37" and p["to_depth"] == "38"
                and float(p["theta_deg"]) == 179.)
    return dict(case=name, seed=seed, proposal=proposal, traced=info["depth_traced"],
                seconds=info["depth_check_ms"]/1000, passed=int(info["depth_passed"]),
                upper_pct=100*info["depth_upper"], element=jump["worst_element"],
                change_pct=100*float(jump["abs_change"]), radius_pp=100*float(jump["paired95"]),
                max_radius_pp=100*max(float(r["paired95"]) for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", default="bin/fem_cuda", type=Path,
                        help="bin/fem_cuda for the benchmark or bin/fem_cpu for FP64")
    parser.add_argument("--output", default="results/hollow-checks.csv", type=Path)
    parser.add_argument("--case", choices=["all", "single", "cone"], default="all")
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as work, args.output.open("w", newline="") as stream:
        groups = {}
        writer = None
        for case in cases():
            if args.case not in ("all", case[0]):
                continue
            for method in ["native", "returns"]:
                row = measure(args.solver.resolve(), Path(work), case, method)
                groups.setdefault((case[0], method), []).append(row)
                if writer is None:
                    writer = csv.DictWriter(stream, row.keys())
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
    for (name, method), rows in groups.items():
        avg = statistics.mean(r["seconds"] for r in rows)
        med = statistics.median(r["radius_pp"] for r in rows)
        worst = statistics.mean(r["max_radius_pp"] for r in rows)
        passed = sum(r["passed"] for r in rows)
        print(f"{name} {method}: {passed}/{len(rows)} passed, mean {avg:.3f}s, "
              f"median radius of 37 -> 38 at 179 deg {med:.4f} pp, mean of maxima {worst:.4f} pp")


if __name__ == "__main__":
    main()
