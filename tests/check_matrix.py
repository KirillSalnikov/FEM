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


def generate(binary, root, name, symmetry):
    file = root / (name + ".csv")
    cmd = [binary, "--ka", "3", "--mu", "0", "--tmatrix", "--lin", "10",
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
    angles = angular_error(root / "compact.csv", root / "full.csv")
    assert angles["elements"] == 16 and angles["max_pct"] < 1e-5
    truncated = root / "truncated.femt"
    truncated.write_bytes(path.read_bytes()[:-1])
    try:
        Matrix(truncated)
    except ValueError:
        pass
    else:
        raise AssertionError("truncated matrix accepted")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        check(sys.argv[1], Path(work))
    print("Matrix reader and comparison checks passed")
