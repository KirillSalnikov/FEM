#!/usr/bin/env python3
"""Read FEM-T1 matrices as mapped NumPy arrays. Use --mode for a single entry."""

import argparse
import json
from pathlib import Path

import numpy as np


def mode_id(l, m, p):
    if l < 1 or abs(m) > l or p not in (0, 1):
        raise ValueError("expected l >= 1, |m| <= l, p = 0 or 1")
    return 2 * (l * l + l + m - 1) + p


def modes(order):
    """Integer columns l, m, p for zero-based input or output indices."""
    i = np.arange(2 * order * (order + 2))
    l = np.sqrt(i // 2 + 1).astype(int)
    return np.column_stack((l, i // 2 + 1 - l * (l + 1), i % 2))


class Matrix:
    def __init__(self, path):
        path = Path(path)
        with path.open("rb") as f:
            self.info = h = json.loads(f.readline(65536))
            offset = f.tell()
        if h["format"] != "FEM-T1" or h["coefficient_bytes"] not in (8, 16):
            raise ValueError("unsupported matrix format")
        nb, ni, nc = (int(h[k]) for k in ("bands", "ids", "stored_coefficients"))
        if min(nb, ni, nc) < 1:
            raise ValueError("empty table")
        if offset + 20 * nb + 4 * ni + nc * h["coefficient_bytes"] != path.stat().st_size:
            raise ValueError("file length does not match the header")
        self.bands = np.memmap(path, "<i4", "r", offset=offset, shape=(nb, 5))
        self.ids = np.memmap(path, "<i4", "r", offset=offset + 20 * nb, shape=(ni,))
        self.values = np.memmap(path, "<c%d" % h["coefficient_bytes"], "r",
                                offset=offset + 20 * nb + 4 * ni, shape=(nc,))
        self.shape = tuple(2 * h[k] * (h[k] + 2) for k in ("lout", "lin"))
        self.in_modes = modes(h["lin"])
        self.out_modes = modes(h["lout"])

    def row(self, i):
        """Return pairs of (input indices, values) including reflected rows."""
        if not 0 <= i < self.shape[0]:
            raise IndexError(i)
        _, m, p = self.out_modes[i]
        reflected = self.info["vertical"] and m < 0
        if reflected:
            i -= 4 * m
        first, stop = self.bands[:, 0].searchsorted([i, i + 1])
        for _, _, start, n, col in self.bands[first:stop]:
            ids = self.ids[col:col+n]
            data = self.values[start:start+n]
            if reflected:
                orders, pol = self.in_modes[ids, 1:].T
                ids = ids - 4 * orders
                data = data * (1 - 2 * ((p + m + pol + orders) % 2))
            yield ids, data

    def entry(self, out_mode, in_mode):
        j = mode_id(*in_mode)
        if j >= self.shape[1]:
            raise IndexError(j)
        for ids, data in self.row(mode_id(*out_mode)):
            match = np.flatnonzero(ids == j)
            if len(match):
                return complex(data[match[0]])
        return 0j

    def apply(self, incident):
        """Apply T to a modal vector or stack of columns without expanding T."""
        incident = np.asarray(incident)
        if incident.ndim not in (1, 2) or incident.shape[0] != self.shape[1]:
            raise ValueError("incident array must have shape (Nin,) or (Nin, K)")
        out = np.zeros((self.shape[0],) + incident.shape[1:], dtype=complex)
        for i in range(len(out)):
            for ids, data in self.row(i):
                out[i] += data @ incident[ids]
        return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path)
    cli.add_argument("--mode", nargs=6, type=int, metavar=("LO", "MO", "PO", "LI", "MI", "PI"))
    args = cli.parse_args()
    t = Matrix(args.path)
    if args.mode:
        print(t.entry(args.mode[:3], args.mode[3:]))
    else:
        print(json.dumps(t.info, indent=2))
        print("Uncompressed dimensions", *t.shape)
