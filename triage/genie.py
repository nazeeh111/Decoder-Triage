"""A model upper bound on the value of seeing the other detector sector.

Within each two-layer block sum all internal fault histories. Reveal only
the cross-block fault configuration to an ideal extra decoder. Its residual
risk lower-bounds the residual risk of any decoder that only gets all detectors.
The calculation consumes just the Z checks for the current shot.
"""

import ctypes as ct
from pathlib import Path

import numpy as np

from .decoders import layers
from .probe import indices


def project_map(sites):
    m = np.arange(65536, dtype=np.int64)
    out = np.zeros_like(m)
    for j, k in enumerate(sites):
        out |= ((m >> k) & 1) << j
    return out


def joint(faults, size):
    """Return unconditional mass and logical signed mass for each XOR symptom."""
    mass = np.zeros((2, size))
    mass[:, 0] = 1.0
    order = np.arange(size)
    for mask, bit, p in faults:
        # Independent mechanisms only. DEM separators have been removed by XOR.
        take = mass[:, order ^ mask] * p
        if bit:
            take[1] *= -1
        mass *= 1 - p
        mass += take
    return mass


def block_kernel(internal, crossing, seen, boundary):
    """Contract a block. Axis order is visible residual, outgoing mask, statistic."""
    mapper = project_map(seen)
    project_a = project_map(boundary)
    b0, b1 = joint(internal, 65536)
    a0, a1 = joint([(project_a[m], l, p) for m, l, p in crossing], 256)
    cols = []
    for internal_mass, alpha in [(b0, a0), (b1, a1), (np.abs(b1), a0)]:
        # Revealing the crossing faults makes only their probability matter
        # for the absolute posterior. Cancellation inside the block remains.
        small = np.bincount(mapper, weights=internal_mass, minlength=256)
        block = np.zeros((256, 16))
        for last in range(16):
            residual = small[np.arange(256) ^ (last << 4)]
            block += residual[:, None] * alpha[last::16][None, :]
        cols.append(block)
    k = np.stack(cols, axis=2)
    if not np.isclose(k[:, :, 0].sum(), 1.0):
        raise ValueError("Incomplete block mass")
    return k


def tables(dem):
    groups = layers(dem)
    r = len(groups) - 1
    memo = {}
    out = []
    for t in range(0, r + 1, 2):
        # A padded singleton at the end has no outgoing mechanism.
        internal = list(groups[t])
        crossing = []
        if t + 1 <= r:
            for mask, bit, prob in groups[t + 1]:
                if mask < 256:
                    internal.append((mask << 8, bit, prob))
                else:
                    crossing.append((mask, bit, prob))

        def pair(i):
            return indices(i, r) + tuple(q + 8 for q in indices(i + 1, r))

        key = tuple(internal), tuple(crossing), pair(t), pair(t + 1)
        if key not in memo:
            memo[key] = block_kernel(*key)
        out.append(memo[key])
    return np.ascontiguousarray(out)


def reference(table, row):
    """Python contraction returning unnormalized visible, signed, and genie mass."""
    rounds = len(row) // 8
    masks = [
        sum(int(row[t * 8 - 4 + k]) << j for j, k in enumerate(indices(t, rounds)))
        for t in range(rounds + 1)
    ] + [0]
    v = np.zeros((16, 3))
    v[0] = 1
    for j, block in enumerate(table):
        obs = masks[2 * j] + 16 * masks[2 * j + 1]
        v = (block[np.arange(16) ^ obs] * v[:, None, :]).sum(axis=0)
    return v[0]


class Genie:
    """Compile a detector-sector bound for shots with positive visible mass.

    Reject models lacking full visible support. A sufficient condition is
    one positive-probability singleton per visible position, with every
    nontrivial mechanism also having positive absence probability.
    """

    def __init__(self, dem, path="work/genie.so"):
        self.rounds = dem.num_detectors // 8
        for t, group in enumerate(layers(dem)):
            if any(not 0 <= p < 1 for _, _, p in group):
                raise ValueError("Expected nondeterministic model")
            singles = {mask for mask, _, p in group if p > 0}
            if any(1 << j not in singles for j in indices(t, self.rounds)):
                raise ValueError("Cannot establish positive visible mass")
        self.table = tables(dem)
        self.ptr = self.table.ctypes.data
        self.calc = ct.CDLL(str(Path(path).resolve())).block_bound
        self.calc.argtypes = [
            ct.c_void_p,
            ct.c_void_p,
            ct.c_int,
            ct.POINTER(ct.c_double),
        ]
        self.calc.restype = ct.c_double
        self.scratch = ct.c_double()

    def __call__(self, row):
        if (
            row.shape != (8 * self.rounds,)
            or row.dtype != np.bool_
            or not row.flags.c_contiguous
        ):
            raise ValueError("Expected unpacked contiguous bools")
        signed = self.calc(
            self.ptr, row.ctypes.data, self.rounds, ct.byref(self.scratch)
        )
        margin = abs(signed)
        benefit = (self.scratch.value - margin) * 0.5
        return int(signed < 0), margin, max(0.0, benefit)
