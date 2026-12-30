"""Small end-to-end checks. No external solver or Python packages required."""
import cmath
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def table(file):
    with file.open() as stream:
        rows = list(csv.reader(stream))
    data = [[float(v) for v in row] for row in rows[1:]]
    require(data and all(math.isfinite(v) for row in data for v in row),
            "empty or nonfinite output")
    return data


def run(binary, *opts, fail=False):
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "nested" / "mueller.csv"
        p = subprocess.run([binary, *map(str, opts), "--output", str(path)],
                           capture_output=True, text=True)
        if fail:
            require(p.returncode and not path.exists(), "accepted invalid run " + str(opts))
            return
        require(p.returncode == 0, p.stderr)
        jones = path.with_name("mueller_jones.csv")
        return json.loads(p.stdout), table(path), table(jones) if jones.exists() else []


def compare(lhs, rhs):
    require(len(lhs) == len(rhs) > 0, "row count")
    worst = 0.
    for a, b in zip(lhs, rhs):
        require(a[:2] == b[:2] and len(a) == len(b), "different grid")
        scale = max(1e-14, *map(abs, b[2:]))
        worst = max(worst, max(abs(x-y) for x, y in zip(a[2:], b[2:])) / scale)
    return worst


def rosette(*binaries):
    shaft, diameter = 1.7503048374984227, 1.
    tip = math.sqrt(3) * math.tan(math.radians(62)) / 4.
    opts = ["--particle", 3, shaft, diameter]
    fixed = ["--depth", 3, "--beta", 54, "--gamma", 9, "--phi", 3, "--theta-points", 11,
             "--ka", 200, "--precision", "double", "--jones"]
    for i, binary in enumerate(binaries):
        meta, rows, out = run(binary, *opts, "--rosette-joined", *fixed)
        require(meta["shape"] == "bullet-rosette" and meta["rosette_joined"] and
                meta["shadow"] == "convex-hull" and meta["components"] == 6 and
                meta["faces"] == 78, "native rosette")
        _, _, explicit = run(binary, *opts, tip, "--rosette-joined", *fixed)
        require(compare(out, explicit) < 1.e-9, "default tip angle")
        meta, _, gap = run(binary, *opts, *fixed)
        require(not meta["rosette_joined"] and compare(out, gap) > .01, "rosette gap")
        for join, ref in [([], gap), (["--rosette-joined"], out)]:
            for mode, links in [("split", 256), ("whole", 169)]:
                common = [*opts, *join, *fixed, "--bullet-operator", "on", "--mesh-panels", mode]
                shared, _, values = run(binary, *common)
                require(shared["bullet_links"] == links and shared["trace_precision"] == "double" and
                        compare(values, ref) < 3.e-6, "local bullet transfer or whole cap")
                if i:
                    info, _, mixed = run(binary, *common, "--trace-precision", "mixed")
                    require(info["trace_precision"] == "mixed" and compare(mixed, values) < 2.e-5,
                            "protected mixed trace")
        _, _, silhouette = run(binary, *opts, "--rosette-joined", "--shadow", "silhouette", *fixed)
        require(compare(out, silhouette) > .01, "shadow convention")
        if i:
            require(compare(out, reference) < 2.e-6, "CPU/GPU joined rosette")
        else:
            reference = out
    run(binaries[0], *opts, *fixed, "--trace-precision", "mixed", fail=True)
    for extra in [("--bullet-operator","on"), ("--bullet-operator","yes"), ("--trace-precision","auto"),
                  ("--rosette-joined",), ("--particle",3,1,1,.4,"--rosette-joined"),
                  ("--particle",3,1,0), (*opts,"--obj","examples/elbow.obj"),
                  (*opts,"--mu",.2), (*opts,"--caps","whole")]:
        run(binaries[0], *extra, *fixed, fail=True)


def absorption(*binaries):
    # Axial hexagonal column. Side walls have zero projected area.
    # A finite collection of Fabry-Perot paths gives both poles directly.
    area = 1.5 * math.sqrt(3) * .35**2
    radius = (3. * area / (4. * math.pi))**(1. / 3.)
    for binary in binaries:
        for index in (complex(1., .01), complex(1.3116, .001), complex(1.3116, 10.)):
            for depth in (0, 1, 2, 9):
                meta, _, jones = run(binary, "--mu", 0, "--diameter", .7, "--beta", 0, "--gamma", 0,
                                    "--ka-list", "3,20", "--ri", index.real, index.imag, "--theta-points", 3,
                                    "--dimensionless", "--jones", "--depth", depth, "--cutoff", 0)
                require(meta["kappa"] == index.imag and meta["absorption"] == "integrated",
                        "extinction metadata")
                for ka, angle, pp, ip, ps, ips, sp, isp, ss, iss in jones:
                    if angle == 90:
                        continue
                    k = ka / radius
                    z = cmath.exp(1j * index * k)
                    a = cmath.exp(-1j * k)
                    r = (1. - index) / (1. + index)
                    rr = (r*z)**2
                    f = 1j * area * k*k / (2.*math.pi)
                    if angle == 0:
                        t = (1.-r*r)*z*sum(rr**i for i in range((depth+1)//2))
                        expected = f * (1.-a*t)
                    else:
                        t = (1.-r*r)*z*z*sum(rr**i for i in range(depth//2))
                        expected = f * a*r*(1.-t)
                    tol = 1.e-11 * max(1., abs(f))
                    require(abs(expected-complex(pp, ip)) < tol and
                            abs(expected-(1 if angle == 0 else -1)*complex(ss, iss)) < tol and
                            max(map(abs, (ps, ips, sp, isp))) < tol, "absorbing slab poles")
    options = ["--ka-list", "20,200", "--depth", 4, "--theta-points", 13, "--gamma", 13,
               "--beta", 42, "--ri", 1.3116, .01, "--jones", "--cutoff", 0]
    for geometry in (["--mu", .8], ["--obj", "examples/elbow.obj"],
                     ["--particle", 3, 1.75, 1., "--rosette-joined", "--bullet-operator", "on"]):
        for model in ("surface", "projected"):
            common = [*options, *geometry, "--diffraction", model]
            _, a, x = run(binaries[0], *common)
            for i, binary in enumerate(binaries):
                if i:
                    _, b, y = run(binary, *common)
                    require(compare(b, a) < 1.e-6 and compare(y, x) < 1.e-6, "loss CPU/GPU")
                m, b, _ = run(binary, *common, "--absorption", "centroid")
                require(m["absorption"] == "centroid", "loss metadata")
                # For this incidence on the orthogonal elbow all visible
                # exit patches have constant material length.
                if geometry[0] == "--obj" and model == "projected":
                    require(compare(a, b) < 1.e-7, "constant loss over projected patch")
                else:
                    require(compare(a, b) > 1.e-4, "loss quadrature")
                _, single, _ = run(binary, "--ka", 200, *common[2:])
                require(compare(single, a[13:]) < 1.e-6, "loss and size reuse")
    for args in (["--ri", 1.3, -.01], ["--ri", 1.3, .01, "--precision", "mixed"],
                 ["--ri", 1.3, .01, "--tir-cycles", "on"], ["--absorption", "centroid"],
                 ["--absorption", "off"]):
        run(binaries[0], *args, fail=True)


def parallel_incidence(cpu):
    # Exercise the multi-lane path with an uneven final group, including
    # a shared detector, a singleton pole and the host visibility solver.
    with tempfile.TemporaryDirectory() as work:
        plan = Path(work) / "directions.csv"
        plan.write_text("theta_deg,N_level0,N_level1,N_level2,phi_points\n" +
                        "".join(f"{angle},16,8,4,8\n" for angle in [0, 27, 176, 179.99, 180]))
        opts = ["--ka", 1000, "--ri", 1.3116, 0, "--orientation-plan", plan,
                "--depth", 8, "--low-depth", 4, "--mid-depth", 7, "--fast"]
        for shape in [("--scice-column", "--pair-control", 16),
                      ("--mu", .8, "--diameter", .7),
                      ("--particle-file", "examples/meshes/cube.particle", "--mirror-control")]:
            base, ref, _ = run(cpu, *opts, *shape, "--threads", 1, "--batch", 1)
            require(base["cpu_lanes"] == 1, "serial budget")
            for args in [("--threads", 3), ("--threads", 2, "--batch", 1)]:
                meta, rows, _ = run(cpu, *opts, *shape, *args)
                require((meta["cpu_lanes"] > 1) == (len(args) == 2), "parallel lane selection")
                require(all(meta[k] == base[k] for k in ("traced", "modes", "tir", "depth", "at_limit")),
                        "incidence scheduling changed the traced paths")
                require(compare(rows, ref) < 3e-11, "incidence scheduling drift")


def depth_probe(*binaries):
    with tempfile.TemporaryDirectory() as work:
        plan = Path(work) / "short.csv"
        plan.write_text("theta_deg,N_level0,N_level1,phi_points\n90,4,4,4\n180,4,4,4\n")
        common = ["--ka", 10, "--mu", 0, "--depth", 4, "--orientation-plan", plan,
                  "--precision", "double", "--seed", 711]
        for j, binary in enumerate(binaries):
            base, before, _ = run(binary, *common)
            require(base["depth_status"] == "unchecked" and not base["depth_checked"], "unchecked depth")
            out = Path(work) / "verified.csv"
            cmd = [binary, *map(str, common), "--output", str(out), "--depth-check", "auto",
                   "--depth-samples", "4", "--depth-rtol", "1e-12"]
            result = subprocess.run(cmd, capture_output=True, text=True)
            require(result.returncode == 4, "failed depth checks must return 4 " + result.stderr)
            info = json.loads(result.stdout)
            require(info["depth_checked"] and not info["depth_passed"] and
                    info["depth_status"] == "unresolved", "ignored depth probe")
            require(info["depth_cap"] == 4 and info["depth_max_checked"] == 12 and
                    info["depth_seed"] != info["seed"] and info["depth_mode"] == "shared" and
                    info["depth_traced"] == 4*8,
                    "paired incidence counts or seed")
            require(info["traced"] == base["traced"] and compare(table(out), before) < 1e-8,
                    "depth verification changed the base result")
            with out.with_name("verified_depth.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            require(info["depth_comparisons"] == 3 and info["depth_candidate"] is None,
                    "an unverified tail must not suggest convergence")
            require(len(rows) == 6 and
                    {(x["from_depth"], x["to_depth"]) for x in rows} == {("4","5"),("4","12"),("5","12")},
                    "missing near or far comparison")
            worst = max(float(r["upper"]) for r in rows)
            require(math.isclose(worst, info["depth_upper"], rel_tol=1e-12), "wrong upper bound")
            ref = subprocess.run(cmd + ["--depth-mode", "replay"], capture_output=True, text=True)
            require(ref.returncode == 4, "depth replay changed the exit code " + ref.stderr)
            repeated = json.loads(ref.stdout)
            require(repeated["depth_mode"] == "replay" and repeated["depth_traced"] == 3*4*8,
                    "depth replay must trace each depth separately")
            with out.with_name("verified_depth.csv").open() as stream:
                replay = list(csv.DictReader(stream))
            require(len(replay) == len(rows) and all(
                    all(x[k] == y[k] for k in ["from_depth", "to_depth", "theta_deg", "passed"]) and
                    all(abs(float(x[k])-float(y[k])) < 2e-8 for k in ["abs_change","paired95","upper"])
                    for x, y in zip(rows, replay)), "shared and replayed depths disagree")
            grid = cmd.copy()
            grid[grid.index("auto")] = "sweep"
            action = subprocess.run(grid, capture_output=True, text=True)
            require(action.returncode==4, "depth sweep must respect the tight tolerance " + action.stderr)
            swept = json.loads(action.stdout)
            require(swept["depth_max_checked"] == 16 and swept["depth_comparisons"] == 36 and
                    swept["depth_traced"] == 32, "depth sweep did not share the full trace")
            with out.with_name("verified_depth_profile.csv").open() as stream:
                profile = list(csv.DictReader(stream))
            require(len(profile)==8 and profile[-1]["supported"]=="0" and
                    math.isclose(swept["depth_upper"],float(profile[0]["upper"]),rel_tol=1e-12),
                    "invalid depth profile")
            if j == 0:
                reference = worst
            else:
                require(abs(worst-reference) < 2e-7, "depth checks CPU/CUDA")
        for extra in [("--depth-check", "5"), ("--depth-check", "4,10"),
                      ("--depth-check", "6,5"), ("--depth-check", "auto", "--depth-samples", 3),
                      ("--depth-rtol", .1), ("--depth-mode", "replay"),
                      ("--depth-check", "auto", "--depth-mode", "unknown"),
                      ("--depth-check", "auto", "--depth-mode", "shared", "--sampling", "beams")]:
            run(binaries[0], *common, *extra, fail=True)
        run(binaries[0], "--ka", 200, "--depth-check", "auto", fail=True)
        for extra in [("--depth-sampling", "orbit"), ("--depth-sampling","returns")]:
            run(binaries[0], *common, "--depth-check", "auto", *extra, fail=True)
        for binary in binaries:
            hollow = ["--ka", "200", "--depth", "37", "--mu", ".8", "--diameter",".7",
                      "--orientation-plan",str(plan), "--depth-check","38,56",
                      "--depth-sampling","returns","--depth-samples","4", "--precision","double"]
            native = None
            for mode in ["shared","replay"]:
                proc = subprocess.run([binary, *hollow, "--depth-mode", mode, "--output", str(out)],
                                      capture_output=True,text=True)
                require(proc.returncode in (0,4), "hollow return sampling rejected " + proc.stderr)
                info=json.loads(proc.stdout)
                require(info["depth_sampling"]=="returns", "missing hollow return proposal")
                if native is None:
                    native=info["depth_upper"]
                else:
                    require(abs(native-info["depth_upper"])<2.e-8, "hollow return replay")
            run(binary, *hollow, "--sampling", "uniform", fail=True)


def pair_control(*binaries):
    # With matching prefixes, an extra pilot on the intermediate level
    # must cancel exactly. Keep the two pilots' flux thresholds identical.
    with tempfile.TemporaryDirectory() as work:
        plan = Path(work) / "pairs.csv"
        plan.write_text("theta_deg,N_level0,N_level1,N_level2,phi_points\n" +
                        "".join(f"{angle},16,16,16,8\n" for angle in [0, 27, 90, 130, 168, 179.9, 180]))
        opts = ["--scice-column", "--ka", 1000, "--ri", 1.3116, 0,
                "--orientation-plan", plan, "--fast", "--depth", 8,
                "--low-depth", 4, "--mid-depth", 7, "--precision", "double",
                "--coarse-flux", 1e-5, "--coarse-aperture", 2e-5,
                "--mid-flux", 1e-5, "--mid-aperture", 2e-5, "--pair-control", 16]
        for j, binary in enumerate(binaries):
            meta, out, _ = run(binary, *opts, "--pair-depth", 4, "--pair-fine-depth", 7)
            require(meta["pair_cells"] > 0 and meta["pair_bins"] == 16 and meta["mirror_control"],
                    "pair pilot missing")
            require(meta["pair_depth"] == 4 and meta["pair_fine_depth"] == 7, "pilot depths")
            one, same, _ = run(binary, *opts, "--pair-depth", 7)
            require(meta["pair_cells"] == 2 * one["pair_cells"], "pair table size")
            require(compare(out, same) < 3e-8, "pair controls fail to telescope")
            if j == 0:
                reference = out
            else:
                require(compare(out, reference) < 3e-8, "pair controls CPU/CUDA")
        # No sample may depend on the adaptive decisions for neighboring angles.
        # Check the transition to the cone, and the pole where the scattering
        # plane is integrated separately.
        plan.write_text("theta_deg,N_level0,N_level1,N_level2,phi_points\n" +
                        "".join(f"{angle},8,8,8,8\n" for angle in [91, 174, 175, 179.1, 179.99, 180]))
        for j, binary in enumerate(binaries):
            common = (*opts, "--sampling", "cone")
            meta, out, _ = run(binary, *common, "--pair-depth", 4, "--pair-fine-depth", 7)
            require(meta["sampling"] == "cone", "wrong density reported")
            _, copied, _ = run(binary, *common, "--pair-depth", 7)
            require(compare(out, copied) < 3e-8, "pair controls fail to telescope in cone")
            _, regular, _ = run(binary, *opts, "--pair-depth", 7)
            require(compare(out[:2], regular[:2]) < 3e-8, "sampling changed outside cone")
            if j == 0:
                reference = out
            else:
                require(compare(out, reference) < 3e-8, "cone sampling CPU/CUDA")
        for extra in [("--pair-depth", 2), ("--pair-fine-depth", 4), ("--pair-control", 0),
                      ("--pair-control", 4, "--caps", "split"),
                      ("--pair-control", 4, "--diffraction", "surface"),
                      ("--pair-control", 4, "--pair-depth", 9)]:
            run(binaries[0], *opts[:-2], *extra, fail=True)
        # A nonempty oblique pilot must also exist for an isolated pole.
        # Compare equal sample prefixes including all corrections.
        for shape in [("--mu", .8, "--diameter", .7),
                      ("--particle", 3, 1.7503048374984227, 1, "--rosette-joined"),
                      ("--particle-file", "examples/meshes/cube.particle"),
                      ("--particle-file", "examples/meshes/elbow.particle")]:
            def schedule(angles):
                plan.write_text("theta_deg,N_level0,N_level1,N_level2,phi_points\n" +
                                "".join(f"{angle},8,8,8,8\n" for angle in angles))
            for j, binary in enumerate(binaries):
                schedule([0, 80, 138, 175, 179, 180])
                common = [*shape, *opts[1:]]
                common[common.index("--depth")+1] = 4
                common[common.index("--low-depth")+1] = 2
                common[common.index("--mid-depth")+1] = 3
                meta, dual, _ = run(binary, *common, "--pair-depth", 2, "--pair-fine-depth", 3)
                other = ["--pair-corners", "on"] if "--rosette-joined" in shape else []
                base, out, _ = run(binary, *common, "--pair-depth", 3, *other)
                if other:
                    require(meta["half_turn_bins"] > 0 and base["matched_bins"] > base["half_turn_bins"],
                            "rosette half-turn or plane continuations missing")
                    legacy, _, _ = run(binary, *common, "--pair-depth", 3, "--pair-corners", "off")
                    require(legacy["matched_bins"] == 0, "could not disable the corner control")
                    knots = ["--pair-slices", 5]
                    fan, all_levels, _ = run(binary, *common, "--pair-depth", 2,
                                             "--pair-fine-depth", 4, *knots)
                    require(fan["fan_bins"] > 0 and fan["pair_slices"] == 5,
                            "no transverse knots on the rosette")
                    _, one_level, _ = run(binary, *common, "--pair-depth", 4, *other, *knots)
                    require(compare(all_levels, one_level) < 3e-8, "triple returns fail to telescope")
                    disabled, no_fan, _ = run(binary, *common, "--pair-depth", 4, *other, "--pair-slices", 0)
                    require(disabled["fan_bins"] == 0 and
                            compare(no_fan[:2] + no_fan[3:], one_level[:2] + one_level[3:]) < 3e-8,
                            "off-band result changed with transverse knots")
                    if j == 0:
                        fan_reference = all_levels
                    else:
                        require(compare(all_levels, fan_reference) < 3e-8, "transverse knots CPU/CUDA")
                    focused, changed, _ = run(binary, *common, "--pair-depth", 3, *other,
                                              "--sampling", "planes")
                    require(focused["sampling"] == "planes" and compare(out[:-1], changed[:-1]) < 3e-8,
                            "plane proposal changed an off-pole result")
                    if j == 0:
                        pole_reference = changed[-1:]
                    else:
                        require(compare(pole_reference, changed[-1:]) < 3e-8, "planes CPU/CUDA")
                # The double reflection from both cavities needs three events
                # after entry. Its additional strips appear only at depth 3.
                require(base["pair_cells"] > 0 and base["pair_cells"] < meta["pair_cells"] <= 2 * base["pair_cells"],
                        "missing facet pilot " + str(shape))
                if shape[0] == "--mu":
                    require(meta["pair_cells"] < 2 * base["pair_cells"], "missing double-reflection strips")
                require(compare(out, dual) < 3e-8, "pair controls fail to telescope " + str(shape))
                schedule([180])
                pole, isolated, _ = run(binary, *common, "--pair-depth", 3, *other)
                require(pole["pair_cells"] > 0 and compare(out[-1:], isolated) < 3e-8,
                        "isolated pole " + str(shape))
                if other:
                    _, single, _ = run(binary, *common, "--pair-depth", 3, *other, "--sampling", "planes")
                    require(compare(single, changed[-1:]) < 3e-8, "isolated plane proposal")
                if j == 0:
                    reference = out
                else:
                    require(compare(out, reference) < 3e-8, "facet controls CPU/CUDA " + str(shape))
        run(binaries[0], "--ka", 200, "--fullauto", "--pair-corners", "on", "--pair-control", 8, fail=True)
        run(binaries[0], "--ka", 200, "--fullauto", "--pair-corners", "bad", fail=True)
        for count in (2, 64):
            run(binaries[0], "--ka", 200, "--particle", 3, 1.75, 1, "--fullauto", "--pair-control", 8,
                "--pair-depth", 4, "--pair-slices", count, fail=True)
        for extra in [(), ("--particle", 3, 1.75, 1, "--theta-range", 0, 174)]:
            run(binaries[0], "--ka", 200, "--fullauto", "--sampling", "planes", *extra, fail=True)
        for extra in [("--mu", .8), ("--symmetry", "none"), ("--theta-range", 0, 174)]:
            run(binaries[0], "--ka", 1000, "--fullauto", "--sampling", "cone", *extra, fail=True)


def tir_orbits(*binaries):
    # Near horizontal incidence the backscatter proposal routinely
    # visits deep orbits. Keep the same physical depth and cutoffs.
    with tempfile.TemporaryDirectory() as work:
        plan = Path(work) / "back.csv"
        plan.write_text("theta_deg,N_level0,N_level1,N_level2,N_level3,phi_points\n"
                        "180,4,2,1,1,1\n")
        opts = ["--ka", 10000, "--scice-column", "--ri", 1.3116, 0,
                "--depth", 96, "--orientation-plan", plan, "--fast", "--restore-weak",
                "--batch", 16, "--seed", 373, "--lattice", "extended", "--mirror-control",
                "--low-depth", 6, "--mid-depth", 20, "--min-flux", 1e-8, "--min-aperture", 2e-7]
        for binary in binaries:
            off, ref, _ = run(binary, *opts, "--tir-cycles", "off")
            on, got, _ = run(binary, *opts, "--tir-cycles", "on")
            require(off["orbit_steps"] == 0 and on["orbit_steps"] > 0, "inactive orbit test")
            require(on["orbit_steps"] % 6 == 0 and on["orbit_steps"] <= on["tir"], "orbit accounting")
            for key in ["modes", "depth", "tir", "at_limit"]:
                require(off[key] == on[key], "changed orbit statistics " + key)
            require(compare(got, ref) < 3e-7, "Jones powers changed the angular diagram")
    run(binaries[0], "--ka", 10, "--mu", .8, "--diffraction", "projected",
        "--tir-cycles", "on", fail=True)
    run(binaries[0], "--ka", 10, "--tir-cycles", "invalid", fail=True)


def slab(binary, method):
    # At axial incidence only the parallel end faces radiate on the axis.
    # Compare complex Jones amplitudes with the infinite reflection series.
    _, _, rows = run(binary, "--mu", 0, "--beta", 0, "--gamma", 0, "--jones",
                     "--diffraction", method, "--ka-list", "7,21", "--theta-points", 2, "--cutoff", "1e-24")
    n, wavelength = 1.3116, .532
    area = 1.5 * math.sqrt(3) * .35**2
    radius = (3 * area / (4 * math.pi))**(1/3)
    r = (1 - n) / (1 + n)
    worst = 0.
    for ka, theta, *values in rows:
        k = ka / radius
        z = cmath.exp(1j*n*k)
        trans = (1-r*r) * z / (1-r*r*z*z)
        refl = r * (1-z*z) / (1-r*r*z*z)
        factor = 1j * k*k * area * wavelength / (2*math.pi)**2
        q = cmath.exp(-1j*k)
        p = factor * (1-trans*q if theta == 0 else refl*q)
        expected = [p, 0., 0., p if theta == 0 else -p]
        actual = [complex(*values[j:j+2]) for j in range(0, 8, 2)]
        worst = max(worst, max(abs(a-b) for a, b in zip(expected, actual)) / abs(p))
    print("axial series", binary, method, worst)
    require(worst < 1e-9, "round-trip phase or Fresnel coefficient")


def lattice(cpu, gpu=None):
    """Fixed budget, convergence guard, replay, and device reduction."""
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        path = root / "rule.csv"
        header = "theta_deg,N_level0,N_level1,phi_points"
        path.write_text(header + "\n0,4,2,4\n65,8,2,4\n180,4,4,4\n")
        opts = ["--orientation-plan", path, "--ka", 23, "--depth", 5,
                "--lattice", "mbs", "--seed", 0]
        meta, a, _ = run(cpu, *opts, "--batch", 1)
        require(meta["max_low_count"] == 8 and meta["traced"] == (8+4)*8, "prefix reuse")
        meta, b, _ = run(cpu, *opts, "--batch", 13)
        require(compare(a, b) < 1e-11, "two-level replay depends on batch")
        path.write_text(header.replace("phi_points", "N_level2,phi_points") +
                        "\n0,4,2,1,4\n65,8,4,2,4\n180,4,2,2,4\n")
        meta, a, _ = run(cpu, *opts, "--fast", "--batch", 5)
        require(meta["levels"] == 3 and meta["traced"] == (8+4+2)*8, "three-level replay")
        if gpu:
            for precision, tol in [("double", 2e-8), ("mixed", .0003)]:
                _, b, _ = run(gpu, *opts, "--fast", "--precision", precision, "--batch", 11)
                require(compare(a, b) < tol, "lattice CPU/CUDA " + precision)
        # MBS may spend more on the fine correction than on the
        # middle one. The shared Q1 prefix must appear with two counts.
        def budget(binary, n1, n2, batch):
            plan = root / "input.csv"
            plan.write_text("theta_deg,N_level0,N_level1,N_level2,phi_points\n"
                            + "".join(f"{angle},8,{n1},{n2},4\n" for angle in [0, 65, 180]))
            out = root / "external.csv"
            proc = subprocess.run([binary, "--orientation-plan", str(plan), "--ka", "23",
                                   "--depth", "8", "--fast", "--batch", str(batch),
                                   "--lattice", "owen", "--sampling", "uniform", "--seed", "0",
                                   "--output", str(out)], capture_output=True, text=True)
            require(proc.returncode == 0, proc.stderr)
            require(table(root / "external_plan.csv") == table(plan), "external plan changed")
            return table(out)

        value = budget(cpu, 2, 4, 5)
        right = [row[:2] + [a + b - c for a, b, c in zip(row[2:], left[2:], common[2:])]
                 for row, left, common in zip(budget(cpu, 4, 4, 3), budget(cpu, 2, 1, 7),
                                              budget(cpu, 4, 1, 8))]
        require(compare(value, right) < 1.e-10, "Q1 reused with the wrong weight")
        if gpu:
            require(compare(value, budget(gpu, 2, 4, 11)) < 2.e-8, "Owen replay on CUDA")
        solid = ["--scice-column", "--ka", 1000, "--depth", 12, "--mid-depth", 7,
                 "--orientation-plan", path, "--precision", "double", "--fast"]
        meta, a, _ = run(cpu, *solid, "--batch", 4)
        require(meta["sampling"]=="prism" and meta["mu"]==0 and
                abs(meta["height_um"] - 284.2737531813)<1e-8, "wrong column dimensions")
        if gpu:
            _, b, _ = run(gpu, *solid, "--batch", 13)
            require(compare(a, b) < 2e-8, "prism streaming versus CPU")
            # Full rectangular side walls, clipped quadrilaterals and a
            # six-sided cap in the same reduction. Compare with the
            # general FP64 contour even on the exactly forward axis.
            _, mixed, _ = run(gpu, *solid, "--precision", "mixed", "--batch", 13)
            require(compare(a, mixed) < .001, "mixed sinc and contour transforms")
            # More than 64 apertures trigger atomic combination of
            # coherent field tiles, with the last input batch incomplete.
            long_path = ["--scice-column", "--ka", 270, "--depth", 72, "--mid-depth", 7,
                         "--orientation-plan", path, "--fast", "--batch", 13]
            _, a72, _ = run(cpu, *long_path)
            _, b72, _ = run(gpu, *long_path, "--precision", "mixed")
            require(compare(a72, b72) < .001, "deep mixed aperture groups")
        ctrl = [*solid, "--mirror-control", "--lattice", "extended"]
        meta, expected, _ = run(cpu, *ctrl, "--batch", 4)
        require(meta["mirror_control"] and meta["lattice"] == "extended", "missing high-order rule")
        if gpu:
            _, b, _ = run(gpu, *ctrl, "--batch", 13)
            require(compare(expected, b) < 2e-8, "prism control variate CPU/CUDA")
            # Complete azimuth warps, incomplete incidence blocks. The last
            # case computes all sixteen entries, including the chiral blocks.
            for phi, shape in [(32, ["--scice-column", "--mirror-control"]),
                               (128, ["--scice-column", "--sampling", "uniform", "--mirror-control"]),
                               (64, ["--obj", "examples/tetra.obj", "--symmetry", "none"])]:
                plan = root / "warp.csv"
                data = "\n".join(f"{angle},8,4,4,{phi}" for angle in [0, 17, 86, 122, 180])
                plan.write_text("theta_deg,N_level0,N_level1,N_level2,phi_points\n" + data + "\n")
                flags = ["--orientation-plan", plan, "--fast", "--ka", 200, "--depth", 8,
                         "--batch", 13, *shape]
                _, ref, _ = run(cpu, *flags)
                _, value, _ = run(gpu, *flags, "--precision", "mixed")
                require(compare(ref, value) < .001, "mixed warp average disagrees with host")
        for model in ["surface", "projected"]:
            solid = ["--scice-column", "--ka", 10000, "--depth", 10, "--beta", 36.5,
                     "--gamma", 7.3, "--theta-points", 37, "--diffraction", model, "--jones"]
            _, _, a = run(cpu, *solid, "--caps", "split")
            _, _, b = run(cpu, *solid, "--caps", "whole")
            require(compare(a, b) < 1e-7, "merging the cap changed diffraction")
        for bad in ["0,6,2,4", "0,4,8,4", "0,4,2,3", "0,4,2,4\n0,8,2,4", "0,,8,4"]:
            path.write_text(header + "\n" + bad + "\n")
            run(cpu, *opts, fail=True)

        # A failed statistical target must not look like a successful run.
        out = root / "limit.csv"
        cmd = [cpu, "--ka", "12", "--fullauto", "--fast", "--rtol", "1e-12",
               "--max-orientations", "16", "--depth", "4", "--theta-points", "3",
               "--phi-points", "4", "--save-replicas", "--output", str(out)]
        limit = subprocess.run(cmd, capture_output=True, text=True)
        require(limit.returncode == 3 and not json.loads(limit.stdout)["converged"], "sample cap")
        require(len(table(root / "limit_replicas.csv")) == 3*8, "replica count")
        _, b, _ = run(cpu, "--ka", 12, "--depth", 4, "--fast",
                      "--orientation-plan", root / "limit_plan.csv", "--batch", 11)
        require(compare(table(out), b) < 1e-11, "saved plan did not replay")
        _, zero, _ = run(cpu, "--fullauto", "--index", 1)
        require(not any(x for row in zero for x in row[2:]), "transparent medium")


def minimum_plan(cpu):
    """Only grow the requested row in an already converged solution."""
    with tempfile.TemporaryDirectory() as work:
        folder = Path(work)
        rule = folder / "floors.csv"
        header = "theta_deg,N_level0,N_level1,N_level2,phi_points\n"
        state = folder / "avg.fem"
        opt = ["--scice-column", "--ka", 3, "--fast", "--depth", 4,
               "--fullauto", "--rtol", .8, "--allocation", "individual", "--max-orientations", 2048]
        meta, old, _ = run(cpu, *opt, "--phi-points", 1, "--theta-points", 2, "--checkpoint", state)
        require(meta["converged"], "loose reference failed")
        for bad in ["0,4096,128,128,1", "0,256,64,128,1"]:
            rule.write_text(header + bad + "\n")
            run(cpu, *opt, "--min-plan", rule, fail=True)
        rule.write_text(header + "0,1024,128,128,1\n180,1024,256,128,1\n")
        run(cpu, *opt, "--min-plan", rule, "--theta-points", 2, fail=True)
        flags = [*opt, "--min-plan", rule, "--resume", state]
        meta, grown, _ = run(cpu, *flags)
        require(meta["traced"] == 8*128 and old[0] == grown[0], "extra orientations or changed frozen row")
        _, fixed, _ = run(cpu, "--scice-column", "--ka", 3, "--fast", "--depth", 4,
                          "--orientation-plan", rule)
        require(compare(grown, fixed) < 1.e-10, "minimum plan weights")
        meta, replayed, _ = run(cpu, *flags)
        require(meta["traced"] == 0 and replayed == grown, "repeated refinement of a saved row")


def checkpoint(cpu):
    with tempfile.TemporaryDirectory() as work:
        d=Path(work)
        path=d/"prefix.fem"
        args=[cpu,"--scice-column","--ka","1000","--fullauto","--fast","--depth","6",
              "--mid-depth","5","--phi-points","4","--theta-range","73","73","--rtol","1e-8"]
        def attempt(tag, cap, status, *extra):
            out=d/(tag+".csv")
            p=subprocess.run([*args, "--max-orientations", str(cap), "--output", str(out), *map(str,extra)],
                             text=True, capture_output=True)
            require(p.returncode==status, tag+" unexpected checkpoint status "+str(p.returncode)+" "+p.stderr)
            if status in (0,3):
                return table(out),json.loads(p.stdout)
            require(not out.exists(), "wrote invalid checkpoint result")
        orig,m=attempt("first",16,3,"--checkpoint",path)
        replay,n=attempt("replay",16,3,"--resume",path)
        require(n["traced"]==0 and n["previous_traced"]==m["traced"], "repeated finished incidences")
        require(compare(orig,replay)<1.e-13,"checkpoint changed average")
        attempt("overwrite",16,1,"--checkpoint",path)
        attempt("mismatch",16,1,"--resume",path,"--seed",33)
        attempt("changed-generator",16,1,"--resume",path,"--lattice","extended")
        attempt("changed-pilot",16,1,"--resume",path,"--pair-control",8)
        attempt("changed-allocation",16,1,"--resume",path,"--allocation","individual")
        grown,g=attempt("grown",32,3,"--resume",path)
        straight,h=attempt("straight",32,3)
        require(g["traced"]>0 and compare(grown,straight)<1.e-11,"resuming with larger cap")
        previous = d / "larger.fem"
        _, frozen = attempt("old128", 128, 3, "--checkpoint", previous)
        _, converted = attempt("smaller-start", 128, 3, "--restore-weak", "--resume", previous,
                               "--min-restored", 16)
        require(converted["previous_traced"] == frozen["traced"] and converted["max_restored_count"] == 128,
                "missing paired prefix on upgrade")
        data=bytearray(path.read_bytes())
        data[-24]^=1
        path.write_bytes(data)
        attempt("damaged",32,1,"--resume",path)
        path.write_bytes(data[:len(data)//2])
        attempt("truncated",32,1,"--resume",path)


def restore_weak(cpu, gpu=None):
    """Equal prefixes telescope to a direct run. Checkpoint upgrades must add work only once."""
    with tempfile.TemporaryDirectory() as work:
        d = Path(work)
        for exe in (cpu, gpu):
            if not exe:
                continue
            state = d / ("cpu.fem" if exe == cpu else "gpu.fem")
            base = [exe, "--scice-column", "--ka", "43", "--depth", "5", "--mid-depth", "4",
                    "--low-depth", "2", "--fast", "--min-flux", ".002", "--min-aperture", ".001"]

            def simulate(tag, *extra, code=3):
                path = d / (tag + ".csv")
                cmd = [*base, "--fullauto", "--theta-points", "5", "--phi-points", "4", "--rtol", "1e-10",
                       "--max-orientations", "16", "--allocation", "individual", "--output", str(path)]
                p = subprocess.run([*cmd, *map(str, extra)], capture_output=True, text=True)
                require(p.returncode == code, tag + ": " + p.stderr)
                if code == 3:
                    return table(path), json.loads(p.stdout)

            simulate("no-restore", "--min-restored", 16, code=1)
            simulate("beyond", "--min-restored", 32, "--restore-weak", code=1)
            simulate("bad-count", "--min-restored", 23, "--max-orientations", 32,
                     "--restore-weak", code=1)
            before, initial = simulate("initial", "--checkpoint", state)
            simulate("changed", "--resume", state, "--restore-weak", "--min-flux", ".001", code=1)
            fixed, updated = simulate("converted", "--resume", state, "--restore-weak")
            direct, _ = simulate("direct", "--min-flux", "0", "--min-aperture", "0")
            require(compare(before, direct) > 1e-6 and compare(fixed, direct) < 1e-6, "incorrect correction")
            require(updated["restore_weak"] and updated["levels"] == 4 and 3 * updated["traced"] == initial["traced"]
                    and updated["previous_traced"] == initial["traced"], "repeated an old level")
            simulate("downgrade", "--resume", state, code=1)
            _, same = simulate("repeat", "--resume", state, "--restore-weak")
            require(same["traced"] == 0, "repeated fourth level")
            grown, _ = simulate("grown", "--resume", state, "--restore-weak", "--max-orientations", 32,
                                "--min-restored", 32)
            plan = d / "grown_plan.csv"
            _, replay, _ = run(exe, *base[1:], "--restore-weak", "--orientation-plan", plan)
            require(compare(grown, replay) < 1e-6, "four-level plan differs from resumed result")
            run(exe, *base[1:], "--orientation-plan", plan, fail=True)
            plan.write_text("theta_deg,N_level0,N_level1,N_level2,N_level3,phi_points\n82,64,16,8,16,4\n")
            run(exe, *base[1:], "--restore-weak", "--orientation-plan", plan, fail=True)


def series(cpu, gpu=None):
    """The large-column example must stop safely at an insufficient cap."""
    script = Path(__file__).resolve().parents[1] / "examples" / "scice_columns.py"
    with tempfile.TemporaryDirectory() as work:
        d = Path(work) / "run"
        cmd = [sys.executable, str(script), "--output", str(d)]
        dry = subprocess.check_output([*cmd, "--dry-run"], text=True).splitlines()
        require(len(dry) == 20 and all("--scice-column" in line for line in dry)
                and "--depth 640 " in dry[-1] and not d.exists(), "incorrect series plan")
        both = subprocess.check_output([*cmd, "--ka", "1000", "--dry-run", "--restore-weak"],
                                       text=True).splitlines()
        require(len(both) == 2 and all("--restore-weak" in row for row in both), "missing fourth level")
        require("--min-restored 2048" in both[0] and "--min-restored" not in both[1], "axis budget")
        if not gpu:
            return
        cmd += ["--binary", str(gpu), "--ka", "1000", "--rtol", "1e-8"]
        traced = 0
        for n in (16, 32):
            job = subprocess.run([*cmd, "--max-orientations", str(n)], text=True, capture_output=True)
            require(job.returncode and "tolerance not reached" in job.stderr, "ignored series cap")
            require((d / "1000_back.fem").exists() and not (d / "1000.csv").exists(),
                    "lost checkpoint or published incomplete series")
            meta = json.loads((d / "1000_back.json").read_text())
            require(meta["previous_traced"] == traced and meta["traced"] > 0, "lost previous work")
            traced += meta["traced"]
        wrong = subprocess.run([*cmd, "--seed", "0"], text=True, capture_output=True)
        require(wrong.returncode and "incompatible seed" in wrong.stderr, "accepted wrong series seed")


def meshes(cpu, gpu=None):
    """Off-block terms, orientation symmetry, visibility and input validation."""
    examples = Path(__file__).resolve().parents[1] / "examples"
    tetra, elbow = examples / "tetra.obj", examples / "elbow.obj"
    opts = ["--ka", 67, "--depth", 7, "--theta-points", 37, "--diffraction", "projected"]
    run(cpu, *opts, "--mesh-panels", "whole", fail=True)
    run(cpu, *opts, "--obj", tetra, "--mesh-panels", "invalid", fail=True)
    for shape in ["tip6", "d6", "tetra", "elbow"]:
        flags = ["--particle-file", examples / "meshes" / (shape + ".particle"), "--ka-list", "40,1000",
                 "--depth", 5, "--precision", "double", "--jones", "--theta-points", 37,
                 "--beta", 43.121, "--gamma", 7.12, "--phi", 15.3]
        if shape == "tip6":
            flags.extend(["--symmetry", "none"])
        base, _, ref = run(cpu, *flags, "--mesh-panels", "split")
        merge = shape in ("tip6", "d6")
        for exe in (cpu, gpu):
            if exe is None:
                continue
            meta, _, val = run(exe, *flags, "--mesh-panels", "whole")
            require((meta["merged_faces"] > 0) == merge and
                    (meta["panels"] < base["panels"]) == merge, "convex panel coalescing")
            require(compare(ref, val) < 2.e-7, "unchanged complex field for whole panels")
    for file in [tetra, elbow]:
        args = [*opts, "--obj", file, "--orientations", 23, "--phi-points", 4,
                "--precision", "double", "--batch", 11]
        meta, x, _ = run(cpu, *args)
        require(meta["mirror"] == int(file == elbow) and meta["convex"] == int(file == tetra),
                "incorrect symmetry or convexity")
        mixed = max(abs(row[k+2]) for row in x for k in (2, 3, 6, 7, 8, 9, 12, 13))
        require((mixed == 0) == (file == elbow), "forced mirror on asymmetric mesh")
        if gpu:
            info, y, _ = run(gpu, *args)
            require(info["mesh_transport"] == "cuda" and info["host_fallback_batches"] == 0,
                    "small mesh unexpectedly fell back to the CPU")
            require(compare(x, y) < 1.e-7, "mesh device transport and reduction")
        _, fixed, a = run(cpu, *opts, "--obj", file, "--jones")
        if gpu:
            _, device, b = run(gpu, *opts, "--obj", file, "--jones")
            require(compare(a, b) < 1.e-7 and compare(fixed, device) < 1.e-7, "mesh Jones")
        cfg = [*args, "--shadow", "convex-hull"]
        info, hull, _ = run(cpu, *cfg)
        require(info["shadow"] == "convex-hull" and meta["shadow"] == "silhouette", "shadow metadata")
        require((compare(hull, x) < 1.e-8) == (file == tetra), "convex vs reentrant shadow")
        if gpu:
            _, device, _ = run(gpu, *cfg)
            require(compare(hull, device) < 1.e-7, "CUDA shadow hull")
    # Reuse an identical orientation plan with the mesh control on CPU
    # and GPU. Offset incidence batches avoid a warp-aligned special case.
    with tempfile.TemporaryDirectory() as work:
        rule = Path(work) / "orientation.csv"
        rule.write_text("theta_deg,N_level0,N_level1,N_level2,phi_points\n"
                        "0,8,4,4,32\n84,16,8,4,32\n135,8,4,4,32\n180,8,4,4,32\n")
        for shape in ["tetra", "cube", "elbow"]:
            flags = ["--particle-file", examples / "meshes" / (shape + ".particle"),
                     "--ka", 80, "--depth", 8, "--orientation-plan", rule, "--fast",
                     "--mirror-control", "--lattice", "extended", "--shadow", "convex-hull"]
            m, ref, _ = run(cpu, *flags, "--batch", 7)
            require(m["mirror_control"], "missing mesh mirror control")
            if gpu:
                _, value, _ = run(gpu, *flags, "--batch", 13, "--precision", "mixed")
                require(compare(ref, value) < .001, "mesh control CPU/CUDA")
    # At normal incidence the only difference is the extra triangular
    # shadow between the two outer vertices of the notch.
    axis = ["--obj", elbow, "--ka", 40, "--depth", 3, "--beta", 0, "--gamma", 0,
            "--jones", "--theta-points", 2]
    _, _, a = run(cpu, *axis)
    _, _, b = run(cpu, *axis, "--shadow", "convex-hull")
    r = (3 * .85 * (2 * .62 + .76 * .88) / (4 * math.pi)) ** (1 / 3)
    extra = (.5 * 1.24 * .88) * .532 * (40 / (2 * math.pi * r)) ** 2
    expected = [0., extra, 0., 0., 0., 0., 0., extra]
    require(max(abs(x - y - z) for x, y, z in zip(b[0][2:], a[0][2:], expected)) < 1.e-9,
            "wrong convex-hull shadow area")
    require(compare(a[1:], b[1:]) < 1.e-11, "shadow must vanish in the backward direction")
    run(cpu, *axis, "--shadow", "none", fail=True)
    run(cpu, *axis, "--shadow", "convex-hull", "--diffraction", "surface", fail=True)
    run(cpu, "--mu", 0, "--shadow", "convex-hull", fail=True)
    with tempfile.TemporaryDirectory() as work:
        obj = Path(work) / "copy.obj"
        mbs = obj.with_suffix(".particle")
        points = [line.split()[1:] for line in tetra.read_text().splitlines() if line.startswith("v ")]
        faces = [list(map(int, line.split()[1:])) for line in tetra.read_text().splitlines()
                 if line.startswith("f ")]
        # An erroneous symmetry header may not remove any part of the SO(3) domain.
        mbs.write_text("0\n0\n90 60\n\n" + "\n\n".join(
            "\n".join(" ".join(points[i-1]) for i in f) for f in faces))
        obj.write_text("".join("v " + " ".join(p) + "\n" for p in points) + "".join(
            "f " + " ".join(str(i-5) + "/1/1" for i in reversed(f)) + "\n" for f in faces))
        flags = [*opts, "--orientations", 5]
        meta, x, _ = run(cpu, *flags, "--particle-file", mbs)
        _, y, _ = run(cpu, *flags, "--obj", obj)
        require(meta["gamma_range_deg"] == 360 and meta["cosine_range"] == 2, "trusted symmetry header")
        require(compare(x, y) < 1.e-8, "file format or vertex winding")
        obj.write_text(obj.read_text().rsplit("f ", 1)[0])
        run(cpu, *opts, "--obj", obj, fail=True)
        for args in [("--scice-column",), ("--mu", 0), ("--particle-file", mbs),
                     ("--symmetry", "force"), ("--fullauto", "--sampling", "prism")]:
            run(cpu, "--obj", tetra, *opts, *args, fail=True)


def transition(cpu, gpu=None):
    base = ["--ka", 3, "--mu", 0, "--lin", 10, "--lout", 8, "--nt", 12,
            "--nphi", 24, "--nout", 10, "--depth", 3, "--theta-points", 15]
    for args in (["--lin", 5], ["--tmatrix", "--nphi", 22],
                 ["--tmatrix", "--nt", 9], ["--tmatrix", "--nout", 8],
                 ["--tmatrix", "--fullauto"], ["--tmatrix", "--jones"],
                 ["--tmatrix", "--nodal-mean", "--check-lin"],
                 ["--tmatrix", "--order-parts", 2],
                 ["--tmatrix", "--order-parts", 10, "--mean-only"],
                 ["--tmatrix", "--wave-cache-mib", 1],
                 ["--tmatrix", "--mean-only", "--order-parts", 2, "--scaled-cache"],
                 ["--tmatrix", "--mean-only", "--order-parts", 2, "--wave-cache-mib", 8,
                  "--cache-bits", 13, "--dry-run", "--precision", "mixed"],
                 ["--tmatrix", "--mean-only", "--order-parts", 2, "--wave-cache-mib", 8,
                  "--cache-bits", 12, "--scaled-cache", "--dry-run", "--precision", "mixed"],
                 ["--tmatrix", "--mean-only", "--order-parts", 2, "--wave-cache-mib", 1],
                 ["--tmatrix", "--mean-only", "--order-parts", 2, "--wave-cache-mib", 8,
                  "--scaled-cache", "--dry-run", "--precision", "double"],
                 ["--tmatrix", "--order-parts", 2, "--mean-only", "--nodal-mean"],
                 ["--tmatrix", "--mean-only", "--build-only"]):
        run(cpu, *base, *args, fail=True)

    def simulate(exe, *args):
        return run(exe, *base, "--tmatrix", *args)[:2]

    info, direct = simulate(cpu)
    for exe in (cpu, gpu):
        if not exe:
            continue
        meta, partial = simulate(exe, "--mean-only", "--order-parts", 3, "--check-lin")
        require(compare(direct, partial) < 1.e-6 and meta["order_parts"] == 3 and
                0 < meta["peak_coefficients"] < meta["stored_coefficients"], "partitioned Fourier mean")
    no_sym, general = simulate(cpu, "--symmetry", "none", "--mean-only")
    require(info["incidences"] * 24 == no_sym["incidences"] and
            compare(direct, general) < 2e-7, "T-matrix symmetry")
    _, zero = simulate(cpu, "--index", 1.)
    require(all(v == 0. for row in zero for v in row[2:]), "transparent transition matrix")
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "matrix.csv"
        matrix = path.with_name("matrix_T.femt")
        cmd = [cpu, *map(str, base), "--tmatrix", "--output", str(path)]
        def status(option):
            p = subprocess.run(cmd + [option], check=True, text=True, capture_output=True)
            return json.loads(p.stdout)
        dry = status("--dry-run")
        require(dry["indexable"] and dry["minimum_buffer_bytes"] > dry["value_bytes"],
                "incomplete T-matrix footprint estimate")
        def preview(*opts):
            proc = subprocess.run([cpu, "--tmatrix", "--dry-run", *opts],
                                  check=True, text=True, capture_output=True)
            return json.loads(proc.stdout)
        large = preview("--ka", "10000", "--scice-column")
        require(not large["indexable"] and large["value_bytes"] > 1e18, "unsafe large T-matrix")
        mixed = preview("--ka", "10000", "--scice-column", "--precision", "mixed")
        require(mixed["coefficient_bytes"] == 8 and
                2 * mixed["value_bytes"] == large["value_bytes"], "preview CUDA from CPU")
        band = ["--ka", "200", "--scice-column", "--mean-only", "--lin", "512",
                "--lout", "314", "--precision", "mixed"]
        full, streamed = preview(*band), preview(*band, "--order-parts", "3")
        require(not full["indexable"] and streamed["indexable"] and
                full["value_bytes"] == streamed["value_bytes"] and
                streamed["minimum_buffer_bytes"] < 15*2**30, "invalid streaming limits")
        scaled = preview(*band, "--order-parts", "3", "--wave-cache-mib", "512", "--scaled-cache")
        require(.50 < scaled["wave_cache_gib"]/streamed["wave_cache_gib"] < .52
                and scaled["minimum_buffer_bytes"] == streamed["minimum_buffer_bytes"] + scaled["ring_bytes"],
                "compressed ring staging estimate")
        packed = preview(*band, "--order-parts", "3", "--wave-cache-mib", "512", "--cache-bits", "12")
        require(packed["ring_bytes"] * 260 == scaled["ring_bytes"] * 196 and
                .38 < packed["wave_cache_gib"]/streamed["wave_cache_gib"] < .39,
                "12-bit ring staging estimate")
        nodal = preview("--ka", "40", "--scice-column", "--nodal-mean", "--mean-only")
        require(not nodal["constructed"] and nodal["file_payload_bytes"] == 0,
                "nodal diagnostic should not allocate T coefficients")
        require(not matrix.exists() and not path.exists(), "dry run produced files")
        status("--build-only")
        require(matrix.exists() and not path.exists(), "wrong build-only output")
        with matrix.open("rb") as f:
            h = json.loads(f.readline())
            require(h["format"] == "FEM-T1" and h["value_bytes"] == dry["value_bytes"] and
                    20*h["bands"] + 4*h["ids"] + h["value_bytes"] == dry["file_payload_bytes"] and
                    f.tell() + dry["file_payload_bytes"] == matrix.stat().st_size,
                    "inconsistent transition matrix header")
        # Re-evaluate the angular grid from a build-only file. The
        # coefficient layout is data, never a set of trusted offsets.
        for exe in filter(None, [cpu, gpu]):
            meta, replayed, _ = run(exe, "--from-tmatrix", matrix, "--theta-points", 15)
            require(meta["loaded"] and not meta["constructed"] and meta["ka"] == 3 and
                    compare(replayed, direct) < 1.e-7, "loaded operator differs from a fresh projection")
            _, half, _ = run(exe, "--from-tmatrix", matrix, "--theta-points", 8)
            require(compare(half, direct[::2]) < 1.e-7, "new detector grid")
        for extra in (("--from-tmatrix", matrix), ("--ka", 5), ("--fullauto",), ("--mu", 0),
                      ("--symmetry", "none"), ("--build-only",)):
            run(cpu, "--from-tmatrix", matrix, *extra, fail=True)

        contents = matrix.read_bytes()
        header, payload = contents.split(b"\n", 1)
        for bad in (b"{}", contents[:-1], contents+b"x", contents[:-8]+b"\xff"*8,
                    header+b"\n"+b"\xff"*8+payload[8:], contents.replace(b'"ids":', b'"ids":1,"ids":')):
            matrix.write_bytes(bad)
            run(cpu, "--from-tmatrix", matrix, fail=True)
        matrix.write_bytes(contents)
        path.symlink_to(matrix)
        attempt = subprocess.run([cpu, "--from-tmatrix", str(matrix), "--output", str(path)],
                                 capture_output=True)
        require(attempt.returncode and matrix.read_bytes() == contents, "overwrote input T-matrix")
        path.unlink()
        matrix.unlink()
        status("--mean-only")
        require(not matrix.exists() and path.exists(), "wrong mean-only output")
        no_matrix = subprocess.run(cmd + ["--nodal-mean", "--mean-only"],
                                   check=True, text=True, capture_output=True)
        a = table(path)
        require(not matrix.exists() and not json.loads(no_matrix.stdout)["constructed"],
                "constructed unused T-matrix")
        delta = status("--check-lin")["input_projection_delta"]
        b = table(path.with_name("matrix_nodal.csv"))
        require(compare(a, b) < 1e-12 and
                abs(compare(table(path), b) - delta) < 1e-10, "input truncation check")
    if gpu:
        _, nodal = simulate(gpu, "--nodal-mean", "--mean-only")
        require(compare(nodal, a) < 2e-6, "CPU vs CUDA nodal quadrature")
        _, cross = simulate(gpu)
        _, mixed = simulate(gpu, "--precision", "mixed")
        require(compare(direct, cross) < 2e-6 and compare(direct, mixed) < 2e-4,
                "CPU vs CUDA projection")
        for model in ("surface", "projected"):
            args = ["--ka", 3, "--obj", "examples/tetra.obj", "--depth", 1, "--tmatrix",
                    "--lin", 4, "--lout", 5, "--diffraction", model, "--theta-points", 7]
            _, a, _ = run(cpu, *args)
            _, b, _ = run(gpu, *args)
            require(compare(a, b) < 2e-7, "mesh projection")
        with tempfile.TemporaryDirectory() as work:
            fn = Path(work)/"cached.csv"
            cmd = ["--ka", "4", "--tmatrix", "--depth", "2", "--obj", "examples/tetra.obj",
                   "--lin", "10", "--lout", "6", "--precision", "mixed", "--output", str(fn)]
            subprocess.run([gpu, *cmd], check=True, capture_output=True)
            saved = fn.with_name("cached_T.femt")
            for exe in (gpu, cpu):
                meta, output, _ = run(exe, "--from-tmatrix", saved)
                require(meta["coefficient_bytes"] == 8 and
                        meta["working_coefficient_bytes"] == (8 if exe == gpu else 16)
                        and compare(table(fn), output) < 1.e-5, "reading mixed geometry matrix")
        # A trace may feed more than one packed FFT panel. Test a
        # deliberately short final panel as well as an explicit batch cap.
        args = ["--ka", 14, "--scice-column", "--depth", 5, "--tmatrix", "--mean-only",
                "--precision", "mixed", "--lin", 72, "--lout", 32, "--theta-points", 17,
                "--nt", 98, "--nphi", 192, "--check-lin"]
        wide, a, _ = run(gpu, *args)
        small, b, _ = run(gpu, *args, "--batch", 19)
        require(small["front"] <= 19 and small["batch"] <= 19 and wide["front"] >= wide["batch"],
                "trace and transform batch caps")
        require(compare(a, b) < 1.e-5 and
                abs(wide["input_projection_delta"]-small["input_projection_delta"]) < 1.e-5,
                "packed FFT input across batch boundaries")
        require(wide["incident_fft_parts"] == 1, "missing incident Fourier projection")
        for limit, extra in [(1, []), (64, []), (64, ["--scaled-cache"]), (64, ["--cache-bits", 12])]:
            p, cached, _ = run(gpu, *args, "--order-parts", 3, "--wave-cache-mib", limit, *extra)
            require(p["cache_writes"] > 0 and p["cache_reads"] == 2*p["cache_writes"]
                    and p["cache_bytes"] == p["cache_writes"] * p["ring_bytes"] <= limit*2**20
                    and bool(p["scaled_cache"]) == bool(extra)
                    and p["cache_bits"] == (12 if 12 in extra else 16 if extra else 0), "wave cache allocation")
            n = p["incidences"]
            require((n < p["incident_evaluations"] < 3*n if limit == 1
                     else p["incident_evaluations"] == n), "wrong number of cached polar rings")
            require(compare(a, cached) < (2e-3 if 12 in extra else 3e-4 if extra else 1.e-5),
                    "cache transfer changed mean")
        args = ["--ka", 9, "--scice-column", "--depth", 3, "--tmatrix", "--mean-only",
                "--lin", 64, "--lout", 64, "--theta-points", 7,
                "--nt", 66, "--nphi", 132, "--nout", 65, "--batch", 13]
        slow, ref, _ = run(gpu, *args, "--precision", "double")
        fast, value, _ = run(gpu, *args, "--precision", "mixed")
        require(slow["outgoing_blas_parts"] == 0 and fast["outgoing_blas_parts"] == 1
                and compare(value, ref) < 3e-4, "polar BLAS with odd final panel")

        # Exercise the warp sum, batched rotations and circular channels
        # on a small object where a separate double host run is inexpensive.
        for shape, lin, lout in [(["--mu", 0], 48, 24), (["--obj", "examples/tetra.obj"], 7, 12),
                                 (["--obj", "examples/tetra.obj", "--symmetry", "none"], 24, 8),
                                 (["--particle-file", "examples/meshes/tip6.particle"], 24, 8)]:
            args = ["--ka", 4, *shape, "--depth", 2, "--tmatrix", "--check-lin", "--mean-only",
                    "--lin", lin, "--lout", lout, "--theta-points", 9]
            host, expected, _ = run(cpu, *args)
            for precision, eps in (("double", 2e-7), ("mixed", 3e-4)):
                info, actual, _ = run(gpu, *args, "--precision", precision)
                require(compare(expected, actual) < eps, "batched polar contractions")
                require(abs(info["input_projection_delta"]-host["input_projection_delta"]) < eps,
                        "check-lin via circular channels")
    print("T-matrix checks passed")



def beam_sampling(cpu, gpu=None):
    """Beam nodes must couple across levels, shadow layouts and batch sizes."""
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        path = root / "rule.csv"
        header = "theta_deg,N_level0,N_level1,N_level2,phi_points"
        path.write_text(header + "\n0,32,8,4,64\n56,128,64,16,64\n121,64,32,8,64\n180,32,16,4,64\n")
        opts = ["--orientation-plan", path, "--ka", 200, "--depth", 8,
                "--sampling", "beams", "--fast"]
        run(cpu, *opts, "--scice-column", fail=True)
        if not gpu:
            return
        meshes = Path(__file__).resolve().parents[1] / "examples" / "meshes"
        run(gpu, *opts, "--mu", .8, "--precision", "mixed", fail=True)
        run(gpu, *opts, "--particle-file", meshes / "elbow.particle", fail=True)
        run(gpu, *opts, "--scice-column", "--precision", "double", fail=True)
        run(gpu, "--fullauto", "--ka", 200, "--fast", "--scice-column",
            "--sampling", "beams", "--phi-points", 16, fail=True)
        for obj in [("--scice-column",), ("--particle-file", meshes / "cube.particle",
                                         "--mesh-panels", "whole", "--shadow", "convex-hull"),
                    ("--particle-file", meshes / "tip6.particle", "--symmetry", "none")]:
            meta, a, _ = run(gpu, *opts, *obj, "--batch", 1024, "--mirror-control")
            small, b, _ = run(gpu, *opts, *obj, "--batch", 43, "--mirror-control")
            require(meta["sampling"] == small["sampling"] == "beams", "missing beam guide")
            require(compare(a, b) < 3.e-5, "beam density depends on ray queue order")
        # A change in the proposal cannot silently reuse the old sample prefix.
        state = root / "guide.fem"
        args = ["--ka", 80, "--scice-column", "--fast", "--fullauto",
                "--max-orientations", 1024, "--theta-range", 64, 64, "--theta-points", 1,
                "--depth", 8, "--rtol", .9, "--checkpoint", state]
        _, x, _ = run(gpu, *args, "--sampling", "beams")
        args[-2] = "--resume"
        _, y, _ = run(gpu, *args, "--sampling", "beams")
        require(compare(x, y) < 1.e-12, "beam checkpoint changed")
        run(gpu, *args, "--sampling", "uniform", fail=True)


def main():
    cpu = sys.argv[1]
    for binary in sys.argv[1:]:
        for method in ["surface", "projected"]:
            slab(binary, method)
    for args in [("--allocation", "individual"), ("--fullauto", "--allocation", "unknown"),
                 ("--fullauto", "--mirror-control", "--diffraction", "surface"), ("--fullauto", "--lattice", "unknown"),
                 ("--scice-column", "--mu", 0), ("--scice-column", "--ka-list", "1000,2000"),
                 ("--fullauto", "--sampling", "prism"), ("--fullauto", "--mid-depth", 7),
                 ("--caps", "whole"), ("--caps", "unknown"), ("--fullauto", "--orientations", 4), ("--fullauto", "--max-orientations", 15),
                 ("--fullauto", "--rtol", 0.), ("--fullauto", "--ka-list", "7,8"),
                 ("--rtol", .01), ("--precision", "float"), ("--fullauto", "--phi-points", 3),
                 ("--max-depth", 1), ("--mu", 1), ("--ri", 1.3, -.01),
                 ("--ka-list", "1,1"), ("--phi-points", 2, "--jones"),
                 ("--orientations", 2, "--beta", 30), ("--diffraction", "unknown"),
                 ("--particle", 2, 1, .7), ("--theta-range", 180, 90)]:
        run(cpu, *args, fail=True)
    for method in ["surface", "projected"]:
        opts = ["--diffraction", method, "--jones", "--theta-points", 13, "--phi", 37]
        with tempfile.TemporaryDirectory() as work:
            grid = Path(work) / "theta.txt"
            grid.write_text("0 10.1 90 180\n")
            _, subset, _ = run(cpu, "--diffraction", method, "--theta-grid-file", grid,
                               "--particle", 1, 2, 1.4, "--depth", 2)
            require([row[1] for row in subset] == [0, 10.1, 90, 180], "custom theta grid")
            k = 2*math.pi/.532
            eq = (3*1.5*math.sqrt(3)*.7**2*2/(4*math.pi))**(1/3)
            require(math.isclose(subset[0][0], k*eq), "equal-volume radius")
        for beta in [0, 31]:
            _, m, _ = run(cpu, "--ka", 7, "--beta", beta, "--ri", 1, 0, *opts)
            require(all(not any(row[2:]) for row in m), "identical media")
        c, m, j = run(cpu, "--ka-list", "7,15", "--depth", 5, *opts)
        require(c["at_limit"] and len(m) == 26 and len(j) == 26, "explicit depth or sizes")
        _, single, _ = run(cpu, "--k-eq", 15, "--particle", 10, 1, .7, 48.81407483429036,
                           "--max-reflections", 5, *opts)
        require(compare(single, m[13:]) < 1e-8, "rescaling or shape conversion")
        _, dim, _ = run(cpu, "--ka", 7, "--dimensionless", "--depth", 5, *opts)
        factor = (.532/(2*math.pi))**2
        dim = [a[:2]+[x*factor for x in a[2:]] for a in dim]
        require(compare(m[:13], dim) < 1e-12, "differential cross section scale")
        for a, b in zip(m, j):
            intensity = .5 * sum(x*x for x in b[2:])
            require(math.isclose(a[2], intensity, rel_tol=1e-12), "Jones / Mueller")
        pose = ["--orientations", 3, "--seed", 22, "--ka", 7, "--depth", 6,
                "--diffraction", method, "--phi-points", 4, "--theta-points", 67]
        _, grouped, _ = run(cpu, "--batch", 3, *pose)
        _, serial, _ = run(cpu, "--batch", 1, *pose)
        require(compare(grouped, serial) < 1e-12, "batch dependence")
        require(all(row[k+2] == 0 for row in grouped for k in [2,3,6,7,8,9,12,13]),
                "missing mirror partner")
        if len(sys.argv) > 2:
            gpu = sys.argv[2]
            _, device, _ = run(gpu, "--batch", 2, *pose)
            # A very long train of consecutive internal reflections.
            deep = ["--ka", 7, "--beta", 46.450865162483645, "--gamma", 2.385726383985798,
                    "--cutoff", "1e-7", *opts]
            cpuinfo, _, a = run(cpu, *deep)
            gpuinfo, _, b = run(gpu, *deep)
            worst = max(compare(grouped, device), compare(a, b))
            print(method, "CPU / CUDA", worst, "max depth", gpuinfo["depth"],
                  "parallel steps", gpuinfo["parallel_steps"])
            require(min(cpuinfo["depth"], gpuinfo["depth"]) > 500, "deep trace missing")
            require(gpuinfo["parallel_steps"] and worst < 2e-7, "GPU transport or diffraction")
    rosette(*sys.argv[1:])
    absorption(*sys.argv[1:])
    parallel_incidence(cpu)
    pair_control(*sys.argv[1:])
    depth_probe(*sys.argv[1:])
    tir_orbits(*sys.argv[1:])
    transition(*sys.argv[1:])
    meshes(*sys.argv[1:])
    checkpoint(cpu)
    minimum_plan(cpu)
    restore_weak(*sys.argv[1:])
    series(*sys.argv[1:])
    lattice(*sys.argv[1:])
    beam_sampling(*sys.argv[1:])
    print("CLI checks passed")


if __name__ == "__main__":
    main()
