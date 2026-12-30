"""Optional NumPy checks for the reader, reflected modes and comparison tools."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from compare_mbs import angular_error, coefficient_error
from read_femt import Matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from verify_scice import floors, pool, T7


def generate(binary, root, name, symmetry, particle=("--mu", "0")):
    file = root / (name + ".csv")
    cmd = [binary, "--ka", "3", *particle, "--tmatrix", "--lin", "10",
           "--lout", "8", "--nt", "12", "--nphi", "24", "--nout", "10",
           "--depth", "3", "--theta-points", "19", "--symmetry", symmetry,
           "--output", str(file)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, env=dict(os.environ, OMP_NUM_THREADS="3"))
    return Matrix(root / (name + "_T.femt"))


def check(binary, root):
    full = generate(binary, root, "full", "none")
    compact = generate(binary, root, "compact", "auto")
    identity = np.eye(full.shape[1])
    dense = full.apply(identity)
    restored = compact.apply(identity)
    np.testing.assert_allclose(dense, restored, rtol=2e-6, atol=1e-8)
    np.testing.assert_allclose(compact.apply(identity[:, 0]), restored[:, 0])
    gen = np.random.default_rng(413)
    x = gen.normal(size=(len(identity), 3)) + 1j*gen.normal(size=(len(identity), 3))
    for mat in (compact, full):
        # Use the individual bands of the same file, so these checks
        # isolate panel indexing from independent quadrature errors.
        expected = np.zeros_like(dense)
        for i in range(len(expected)):
            for cols, data in mat.row(i):
                expected[i, cols] = data
        np.testing.assert_allclose(mat.apply(x), expected @ x, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(mat.apply(x[:, 1]), expected @ x[:, 1], rtol=1e-12, atol=1e-12)
        selection = gen.integers(len(dense), size=2*len(dense))
        rebuilt = np.zeros_like(dense[selection])
        for pos, cols, block in mat.panels(selection, entries=1):
            rebuilt[np.ix_(pos, cols)] = block
        np.testing.assert_array_equal(rebuilt, expected[selection])
    assert compact.entry((2, 1, 0), (1, 0, 0)) == 0j
    assert compact.entry((1, -1, 0), (1, -1, 0)) == restored[0, 0]
    l, m, p = full.in_modes.T
    archive = root / "reference.npz"
    blocks = {"modes": full.in_modes.T}
    for group in range(4):
        for parity in range(2):
            cols = np.flatnonzero((m % 6 == group) & ((l + m + p) % 2 == parity))
            rows = cols[cols < len(dense)]
            blocks[f"s{group}p{parity}"] = dense[rows][:, cols]
    path = root / "compact_T.femt"
    for scale in [1., 2.]:
        np.savez(archive, **{k: v if k == "modes" else scale*v for k, v in blocks.items()})
        value = coefficient_error(path, archive)
        assert abs(value["relative_frobenius_pct"] - 100*(scale-1)/scale) < 1e-5
    # A C1 archive includes the zero entries suppressed by FEM symmetry.
    for order in ["C", "F"]:
        values = np.array(restored, order=order)
        np.savez_compressed(archive, modes=full.in_modes.T, s0p0=values)
        value = coefficient_error(path, archive)
        assert value["reference_group"] == "C1" and value["relative_frobenius_pct"] < 1e-8
        forbidden = np.argwhere((m[:len(values), None] - m[None, :]) % 6)[0]
        values[tuple(forbidden)] = 1+2j
        np.savez(archive, modes=full.in_modes.T, s0p0=values)
        changed = coefficient_error(path, archive)["relative_frobenius_pct"]
        expected = 100*np.sqrt(5.) / np.linalg.norm(values)
        np.testing.assert_allclose(changed, expected, rtol=1e-11)
    # A bullet has a vertical mirror and rotations but no horizontal mirror.
    tip = Path(__file__).resolve().parents[1] / "examples/meshes/tip6.particle"
    m6 = generate(binary, root, "tip", "auto", ["--particle-file", str(tip)])
    values = m6.apply(identity)
    blocks = {"modes": m6.in_modes.T}
    for group in range(4):
        cols = np.flatnonzero(m % 6 == group)
        rows = cols[cols < len(values)]
        blocks[f"s{group}p0"] = values[np.ix_(rows, cols)]
    np.savez(archive, **blocks)
    value = coefficient_error(root / "tip_T.femt", archive)
    assert value["reference_group"] == "C6v" and value["relative_frobenius_pct"] < 1e-8
    for invalid in [dict(blocks, s0p0=values), dict(blocks, modes=m6.in_modes.T[:, ::-1])]:
        np.savez(archive, **invalid)
        try:
            coefficient_error(root / "tip_T.femt", archive)
        except ValueError:
            pass
        else:
            raise AssertionError("incompatible reference matrix accepted")
    angles = angular_error(root / "compact.csv", root / "full.csv")
    assert angles["elements"] == 16 and angles["max_pct"] < 1e-5
    diagram = root / "value.csv"
    diagram.write_text("ka,theta_deg,M11,M12\n7,0,10,1\n7,180,4,-0.1\n")
    ref = root / "reference.dat"
    ref.write_text("ScAngle 2pi*dcos M11 M12\n0 0 10 1\n180 0 4 0\n")
    errors = root / "compare" / "errors.csv"
    result = angular_error(diagram, ref, 1., errors)
    assert result["angles_passing"] == 1 and result["worst_element"] == "M12"
    assert result["theta_at_max_by_element"]["M12"] == 180. and result["max_pct"] == 2.5
    assert np.allclose(np.loadtxt(errors, delimiter=",", skiprows=1)[1], [180, 0, 2.5, 0, .025])
    assert angular_error(diagram, ref, 2.5)["angles_passing"] == 2
    for bad in ["ka,theta_deg,M11,M12\n8,0,10,1\n8,180,4,0\n",
                "theta_deg,M11,M11\n0,10,1\n180,4,0\n"]:
        ref.write_text(bad)
        try:
            angular_error(diagram, ref)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid reference accepted")
    damaged = root / "broken.femt"
    damaged.write_bytes(path.read_bytes())
    # Move the first band by one coefficient without changing file length.
    with damaged.open("r+b") as f:
        f.readline()
        f.seek(8, 1)
        f.write((1).to_bytes(4, "little"))
    try:
        Matrix(damaged)
    except ValueError:
        pass
    else:
        raise AssertionError("inconsistent coefficient offsets accepted")
    truncated = root / "truncated.femt"
    truncated.write_bytes(path.read_bytes()[:-1])
    try:
        Matrix(truncated)
    except ValueError:
        pass
    else:
        raise AssertionError("truncated matrix accepted")


def check_groups():
    # A common multiplicative fluctuation has a nonzero uncertainty
    # for the intensity, while all normalized elements are constant.
    base = np.linspace(.1, 1., 16)
    base[0] = 2.
    first = np.arange(10., 18.)[None, :, None]*base
    second = np.arange(10., 26., 2.)[None, :, None]*base
    a, d = pool(first, second)
    np.testing.assert_allclose(a[0], 15.25*base)
    np.testing.assert_allclose(d[0, :2], 100.*3.5/15.25)
    np.testing.assert_allclose(d[0, 2], 100.*T7*np.sqrt((6.+24.)/8)/2/15.25)
    assert d[0, 3] < 1.e-12 and d[0, -1] < 1.e-12
    b, e = pool(second, first)
    np.testing.assert_allclose(a, b)
    np.testing.assert_allclose(d, e)


def check_floors(root):
    header = "theta_deg,N_level0,N_level1,N_level2,N_level3,phi_points\n"
    src = root / "1000_bulk_plan.csv"
    src.write_text(header + "0,2048,1024,512,128,64\n1,1024,128,128,128,64\n")
    flags = np.asarray([True, False])
    floors(root, root / "extra", 1000, False, [0, 1], flags, 4096)
    plan = root / "extra/1000_bulk_min.csv"
    data = np.loadtxt(plan, delimiter=",", skiprows=1)
    np.testing.assert_array_equal(data, [[0, 4096, 4096, 2048, 512, 64], [1, 1024, 128, 128, 128, 64]])
    for row in ("1,1024,128,256,128,64", "1,1024,400,128,128,64", "1,1024,128,128,128,1"):
        src.write_text(header + "0,2048,1024,512,128,64\n" + row + "\n")
        try:
            floors(root, root / "extra", 1000, False, [0, 1], flags, 4096)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid refinement plan accepted")


if __name__ == "__main__":
    check_groups()
    with tempfile.TemporaryDirectory() as work:
        check(sys.argv[1], Path(work))
        check_floors(Path(work))
    print("Matrix reader and comparison checks passed")
