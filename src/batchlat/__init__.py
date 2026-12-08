"""Batch latency model (initial implementation).

The model describes latency as a straight line in the batch size, which fits the
batch range the deployment usually sees.
"""

import struct

_MAGIC = b"BL0"
_INTERCEPT_SCALE = 1000.0
_LINEAR_SCALE = 10000.0


def _solve(rows):
    if len(rows) < 2:
        return [0.0, 0.0]
    s0 = float(len(rows))
    s1 = 0.0
    s2 = 0.0
    t0 = 0.0
    t1 = 0.0
    for size, latency in rows:
        size = float(size)
        s1 += size
        s2 += size * size
        t0 += latency
        t1 += size * latency
    determinant = s0 * s2 - s1 * s1
    if abs(determinant) < 1e-12:
        return [0.0, 0.0]
    linear = (s0 * t1 - s1 * t0) / determinant
    intercept = (t0 - linear * s1) / s0
    return [intercept, linear]


def fit(samples):
    rows = [(int(size), float(latency)) for size, latency in samples]
    intercept, linear = _solve(rows)
    return {
        "intercept": int(round(intercept * _INTERCEPT_SCALE)),
        "linear": int(round(linear * _LINEAR_SCALE)),
    }


def score(model, queries):
    intercept = model["intercept"] / _INTERCEPT_SCALE
    linear = model["linear"] / _LINEAR_SCALE
    out = []
    for query in queries:
        value = intercept + linear * float(query)
        out.append(value if value > 0.0 else 0.0)
    return out


def serialize(model):
    return _MAGIC + struct.pack(">ii", model["intercept"], model["linear"])


def deserialize(data):
    if data[:3] != _MAGIC:
        raise ValueError("unsupported latency model")
    intercept, linear = struct.unpack(">ii", data[3:11])
    return {"intercept": intercept, "linear": linear}
