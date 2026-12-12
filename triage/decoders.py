"""Shot decoders. Only the ideal circuit and detection events enter here."""

import numpy as np
import pymatching as pm
import stim


def noise_model(ideal, p=0.005):
    """Fixed proxy for this CZ schedule, not Google's calibrated channel."""
    c = stim.Circuit()
    data = [
        t.value
        for op in ideal
        if op.name == "M" and len(op.targets_copy()) == 9
        for t in op.targets_copy()
    ]
    if len(data) != 9:
        raise ValueError("Expected one final nine-qubit data measurement")
    for op in ideal:
        targets = op.targets_copy()
        if op.name == "M":
            c.append("X_ERROR", targets, 2 * p)
        c.append(op)
        if op.name == "CZ":
            c.append("DEPOLARIZE2", targets, p)
        elif op.name in ("H", "X", "Y"):
            c.append("DEPOLARIZE1", targets, p / 10)
        elif op.name == "R":
            c.append("X_ERROR", targets, p)
        elif op.name == "M" and len(targets) == 8:
            c.append("DEPOLARIZE1", data, 0.4 * p)
    return c


def layers(dem):
    """Group each independent DEM mechanism by its first detector layer.

    Separators specify correlated graph components. XOR them back together
    before marginalizing. The first and last layers contain four real bits.
    """
    if dem.num_detectors % 8 or dem.num_observables != 1:
        raise ValueError("Expected eight detectors per round and one logical bit")
    out = [[] for _ in range(dem.num_detectors // 8 + 1)]
    for op in dem.flattened():
        if op.type != "error":
            continue
        dets = set()
        bit = 0
        for t in op.targets_copy():
            if t.is_relative_detector_id():
                dets.symmetric_difference_update([t.val])
            elif t.is_logical_observable_id():
                bit ^= 1
            elif not t.is_separator():
                raise ValueError(t)
        start = (min(dets) + 4) // 8 if dets else 0
        mask = sum(1 << (j + 4 - 8 * start) for j in dets)
        if mask >= (1 << 16):
            raise ValueError("Fault spans more than two layers")
        out[start].append((mask, bit, op.args_copy()[0]))
    return tuple(tuple(sorted(faults)) for faults in out)


def kernel(faults, signed=True):
    """Compute E[(-1)^logical 1{mask=m}] by independent XOR convolution."""
    n = 65536 if any(mask >= 256 for mask, _, _ in faults) else 256
    table = np.zeros(n)
    table[0] = 1.0
    index = np.arange(n)
    for mask, bit, p in faults:
        flip = -p if signed and bit else p
        table = (1 - p) * table + flip * table[index ^ mask]
    return np.ascontiguousarray(table.reshape(-1, 256).T)


class Marginal:
    """Sum over all faults in the independent DEM. Tie goes to zero."""

    def __init__(self, dem, signed=True):
        cache = {}
        self.tables = []
        for group in layers(dem):
            if group not in cache:
                cache[group] = kernel(group, signed)
            self.tables.append(cache[group])
        if any(a.shape != (256, 256) for a in self.tables[:-1]) or self.tables[
            -1
        ].shape != (256, 1):
            raise ValueError("Unsupported layer structure")
        self.perm = np.bitwise_xor.outer(np.arange(256), np.arange(256))

    def evidence(self, syndrome):
        # Shift to align four preparation checks and four terminal checks.
        packed = int.from_bytes(np.packbits(syndrome, bitorder="little"), "little")
        masks = (packed << 4).to_bytes(len(self.tables), "little")
        state = self.tables[0][masks[0]]
        for obs, table in zip(masks[1:], self.tables[1:]):
            state = state[self.perm[obs]] @ table
        return float(state[0])

    def __call__(self, syndrome):
        return int(self.evidence(syndrome) < 0)


class Match:
    def __init__(self, dem, correlated=False):
        self.graph = pm.Matching.from_detector_error_model(
            dem, enable_correlations=correlated
        )
        self.correlated = correlated

    def __call__(self, syndrome):
        pred, w = self.graph.decode(
            syndrome, return_weight=True, enable_correlations=self.correlated
        )
        return int(pred[0]), float(w)


class Complement:
    """Force the opposite boundary parity in one additional matching call."""

    def __init__(self, graph):
        self.alt = pm.Matching()
        n = graph.num_detectors
        self.buf = np.empty(n + 1, dtype=np.uint8)
        for a, b, attrs in graph.edges():
            if attrs["fault_ids"]:
                if b is not None or attrs["fault_ids"] != {0}:
                    raise ValueError("Logical support must be on boundary edges")
                b = n
            if b is None:
                self.alt.add_boundary_edge(a, weight=attrs["weight"])
            else:
                self.alt.add_edge(a, b, weight=attrs["weight"])
        if self.alt.num_detectors != n + 1:
            raise ValueError("Missing logical boundary")

    def cost(self, syndrome, parity):
        self.buf[:-1] = syndrome
        self.buf[-1] = parity
        return float(self.alt.decode(self.buf, return_weight=True)[1])

    def __call__(self, syndrome, match):
        pred, weight = match
        return max(0.0, self.cost(syndrome, 1 - pred) - weight)


class Lazy:
    """Delfosse (arXiv:2001.11427, Algorithm 1) in graph-edge order."""

    def __init__(self, graph):
        self.adj = [[] for _ in range(graph.num_detectors)]
        self.half = {}
        for i, (a, b, attrs) in enumerate(graph.edges()):
            bit = int(0 in attrs["fault_ids"])
            if b is None:
                self.half[a] = bit
            else:
                self.adj[a].append((i, b, bit))
                self.adj[b].append((i, a, bit))

    def __call__(self, syndrome):
        fired = set(np.flatnonzero(syndrome).tolist())
        left = fired.copy()
        pairs = sorted(
            (i, a, b, bit)
            for a in fired
            for i, b, bit in self.adj[a]
            if a < b and b in fired
        )
        parity = 0
        for _, a, b, bit in pairs:
            if a in left and b in left:
                left.remove(a)
                left.remove(b)
                parity ^= bit
        ambiguous = 0
        for a in left:
            if a not in self.half:
                return -1
            ambiguous += any(b in fired for _, b, _ in self.adj[a])
            if ambiguous > 1:
                return -1
            parity ^= self.half[a]
        return parity
