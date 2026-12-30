"""Verify the azimuthal pair integral against FEM's independent fixed-angle CLI."""
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile


def run(cmd, good=True):
    p = subprocess.run([str(x) for x in cmd], text=True, capture_output=True)
    if (p.returncode == 0) != good:
        raise AssertionError((cmd, p.stdout[-300:], p.stderr[-500:]))
    return p.stdout


def close(values, ref, rtol=2e-10):
    assert len(values) == len(ref) == 16
    assert all(math.isfinite(x) for x in values)
    err = max(abs(x - y) for x, y in zip(values, ref))
    assert err <= rtol * ref[0], (err, ref[0], values, ref)


def main(cpu, probe):
    meshes = Path(__file__).resolve().parents[1] / "examples/meshes"
    cases = [
        ["--scice-column", "--diffraction", "projected"],
        ["--diameter", 0.7, "--mu", 0.8, "--diffraction", "projected"],
        ["--particle-file", meshes / "tetra.particle", "--diffraction", "projected"],
        ["--particle-file", meshes / "elbow.particle", "--diffraction", "projected",
         "--shadow", "convex-hull", "--mesh-panels", "whole"],
        ["--diameter", .55, "--mu", 0, "--diffraction", "surface"],
        ["--scice-column", "--ri", 1, 0],
    ]
    with tempfile.TemporaryDirectory() as folder:
        grid = Path(folder) / "theta"
        grid.write_text("0\n1\n42\n90\n175\n180\n")
        direct = Path(folder) / "mueller.csv"
        for index, flags in enumerate(cases):
            args = ["--ka", 17, "--beta", 34.21, "--gamma", 7.08, "--depth", 3,
                    "--theta-grid-file", grid, "--trace-cutoff-jones", 1e-7, *flags]
            run([cpu, *args, "--phi-points", 512, "--output", direct])
            with direct.open() as stream:
                rows = list(csv.reader(stream))[1:]
            for setting in ([], ["--folded"]):
                records = run([probe, *args, *setting, "--check", "--audit-pct", 1]).splitlines()
                assert len(rows) == len(records) == 6
                for line, row in zip(records, rows):
                    data = json.loads(line)
                    assert data["theta_deg"] == float(row[1])
                    assert data["folded"] == bool(setting)
                    n = data["beams"]
                    assert data["pairs"] == n * (n - 1) // 2
                    assert 0 <= data["large_across_families"] <= data["large"] <= data["tested"]
                    assert data["tested"] <= data["pairs"]
                    assert data["within_family_pairs"] <= data["pairs"]
                    close(data["mean"], list(map(float, row[2:])))
                    close(data["direct"], data["mean"])
                    if data["groups"] == 1:
                        close(data["mean"], data["families"])
                    if index == len(cases) - 1:
                        assert n == 0 and not any(data["mean"])
    # The first ring includes real interference between many finite patches.
    # No power threshold is applied to the total, even for an impossible audit cut.
    case = [probe, "--ka", 200, "--depth", 8, "--scice-column", "--beta", 53.1, "--gamma", 13.7,
            "--diffraction", "projected", "--theta-range", 45, 45, "--min-flux", 1e-7,
            "--min-aperture", 5e-6, "--trace-cutoff-jones", 1e-7]
    a = json.loads(run([*case, "--audit-pct", 1, "--check"]))
    b = json.loads(run([*case, "--audit-pct", 1e12]))
    c = json.loads(run(case))
    close(a["mean"], c["mean"])
    close(a["mean"], b["mean"])
    close(a["mean"], a["direct"])
    assert a["diagonal_delta_pct"] > 10 and a["sparse64_delta_pct"] > 5
    assert 0 < a["large"] < a["tested"] < a["pairs"] and b["tested"] == 0
    for bad in (["--audit-pct", 0], ["--audit-pct"], ["--fullauto"], ["--phi-points", 2]):
        run([*case, *bad], good=False)
    print("Azimuthal interference checks passed")


if __name__ == "__main__":
    main(*sys.argv[1:])
