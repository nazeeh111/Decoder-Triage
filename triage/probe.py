"""Fast signed marginal on the Z checks only, with a portable reference."""

import ctypes as ct
from pathlib import Path

import numpy as np

from .decoders import layers


def indices(t, rounds):
    # Indices in padded eight-bit layers. Verify them against the circuit.
    if t == 0:
        return (4, 5, 6, 7)
    if t == rounds:
        return (0, 1, 2, 3)
    return (1, 3, 4, 6)


def check_layout(c):
    coords = c.get_detector_coordinates()
    r = c.num_detectors // 8
    check_sites = [coords[i][:2] for i in range(4)]
    for t in range(1, r):
        z = [coords[8 * t - 4 + i][:2] for i in indices(t, r)]
        if z != check_sites:
            raise ValueError("Different Z-check layout")
    for k, position in enumerate(check_sites):
        if coords[8 * r - 4 + k][-3:-1] != position:
            raise ValueError("Different terminal check ordering")


def projected_tables(dem):
    groups = layers(dem)
    r = len(groups) - 1
    tables = []
    for t, faults in enumerate(groups):
        keep = indices(t, r) + tuple(i + 8 for i in indices(t + 1, r))
        vec = np.zeros(256)
        vec[0] = 1.0
        ids = np.arange(256)
        for mask, bit, p in faults:
            bits = sum(((mask >> k) & 1) << j for j, k in enumerate(keep))
            vec = (1 - p) * vec + (-p if bit else p) * vec[ids ^ bits]
        tables.append(vec.reshape(16, 16).T)
    return np.ascontiguousarray(tables)


class Probe:
    def __init__(self, dem, library="work/project.so"):
        self.table = projected_tables(dem)
        self.r = len(self.table) - 1
        self.ptr = self.table.ctypes.data
        self.run = ct.CDLL(str(Path(library).resolve())).project_z
        self.run.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int]
        self.run.restype = ct.c_int

    def __call__(self, row):
        if (
            row.shape != (8 * self.r,)
            or row.dtype != np.bool_
            or not row.flags.c_contiguous
        ):
            raise ValueError("Expected an unpacked contiguous Boolean row")
        return self.run(self.ptr, row.ctypes.data, self.r)

    def reference(self, row):
        state = np.eye(16)[0]
        for t, mat in enumerate(self.table):
            v = sum(
                int(row[t * 8 - 4 + k]) << i for i, k in enumerate(indices(t, self.r))
            )
            state = state[np.arange(16) ^ v] @ mat
        return int(state[0] < 0)
