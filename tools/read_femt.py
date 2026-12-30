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
        if len(self.ids) != self.shape[1] or (self.ids < 0).any() or (self.ids >= self.shape[1]).any():
            raise ValueError("invalid input mode indices")
        # A panel assumes consecutive coefficient and column ranges inside
        # each row. Check this property before using a mapped file.
        rows, _, start, n, col = self.bands.T
        if (rows[0] < 0 or rows[-1] >= self.shape[0] or (rows[1:] < rows[:-1]).any() or
                (n <= 0).any() or (col < 0).any() or (col.astype(np.int64) + n > ni).any() or
                start[0] != 0 or int(start[-1]) + int(n[-1]) != nc or
                (start[:-1].astype(np.int64) + n[:-1] != start[1:]).any() or
                ((rows[:-1] == rows[1:]) & (col[:-1]+n[:-1] != col[1:])).any()):
            raise ValueError("invalid row or noncontiguous band layout")
        # Avoid promoting and scanning the whole mapped int32 column for each row.
        keys = np.arange(self.shape[0] + 1, dtype='<i4')
        self._edges = np.searchsorted(self.bands[:, 0], keys)

    def row(self, i):
        """Return pairs of (input indices, values) including reflected rows."""
        if not 0 <= i < self.shape[0]:
            raise IndexError(i)
        _, m, p = self.out_modes[i]
        reflected = self.info["vertical"] and m < 0
        if reflected:
            i -= 4 * m
        first, stop = self._edges[i:i+2]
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

    def panels(self, rows, entries=262144):
        """Yield (positions within rows, physical column IDs, dense block).

        The file stores rows consecutively in band order. Modes of a
        given symmetry sector have the same column permutation. Gather
        several rows per NumPy call without expanding structural zeros.
        """
        rows = np.asarray(rows, dtype=np.intp)
        if rows.ndim != 1 or (rows < 0).any() or (rows >= self.shape[0]).any():
            raise IndexError("invalid output rows")
        if entries < 1:
            raise ValueError("expected a positive coefficient budget")
        orders = self.out_modes[rows, 1]
        flip = (orders < 0) & bool(self.info["vertical"])
        stored = rows - np.where(flip, 4*orders, 0)
        first = self._edges[stored]
        stop = self._edges[stored+1]
        live = np.flatnonzero(first < stop)
        if not len(live):
            return
        begin = np.asarray(self.bands[first[live]])
        end = np.asarray(self.bands[stop[live]-1])
        lengths = end[:, 2].astype(np.intp) + end[:, 3] - begin[:, 2]
        starts = begin[:, 2].astype(np.intp)
        cols = begin[:, 4].astype(np.intp)
        if ((starts < 0) | (cols < 0) | (lengths <= 0) |
                (starts+lengths > len(self.values)) | (cols+lengths > len(self.ids))).any():
            raise ValueError("invalid band offsets")
        keys = np.c_[cols, lengths, flip[live]]
        distinct, group = np.unique(keys, axis=0, return_inverse=True)
        for k, (col, width, reflected) in enumerate(distinct):
            members = np.flatnonzero(group == k)
            ids = np.asarray(self.ids[col:col+width])
            if reflected:
                m, p = self.in_modes[ids, 1:].T
                ids = ids - 4*m
                column_sign = 1 - 2*((m+p) % 2)
            step = max(1, entries // int(width))
            # The view only describes legal row starts. Selecting complete
            # contiguous rows avoids an index array for every coefficient.
            windows = np.lib.stride_tricks.sliding_window_view(np.asarray(self.values), width)
            for i in range(0, len(members), step):
                sub = members[i:i+step]
                sel = live[sub]
                values = windows[starts[sub]]
                if reflected:
                    row_sign = 1 - 2*((orders[sel] + self.out_modes[rows[sel], 2]) % 2)
                    values *= row_sign[:, None]
                    values *= column_sign
                yield sel, ids, values

    def apply(self, incident):
        """Apply T to a modal vector or stack of columns without expanding T."""
        incident = np.asarray(incident)
        if incident.ndim not in (1, 2) or incident.shape[0] != self.shape[1]:
            raise ValueError("incident array must have shape (Nin,) or (Nin, K)")
        out = np.zeros((self.shape[0],) + incident.shape[1:], dtype=complex)
        vertical = bool(self.info["vertical"])
        rows = np.flatnonzero(self.out_modes[:, 1] >= 0) if vertical else np.arange(len(out))
        columns = incident[:, None] if incident.ndim == 1 else incident
        result = out[:, None] if incident.ndim == 1 else out
        k = columns.shape[1]
        for sel, ids, data in self.panels(rows):
            r = rows[sel]
            x = columns[ids]
            if not vertical:
                result[r] = data @ x
                continue
            # Apply the same mapped coefficients to the reflected input
            # in the same BLAS call. Only one copy of each row is read.
            m, p = self.in_modes[ids, 1:].T
            mirrored = columns[ids - 4*m] * (1 - 2*((m+p) % 2))[:, None]
            values = data @ np.concatenate((x, mirrored), axis=1)
            result[r] = values[:, :k]
            m, p = self.out_modes[r, 1:].T
            keep = m > 0
            result[(r - 4*m)[keep]] = values[keep, k:] * (1 - 2*((m+p) % 2))[keep, None]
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
