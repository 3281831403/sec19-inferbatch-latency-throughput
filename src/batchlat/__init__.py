"""Batch latency model.

Latency grows quadratically with the batch size::

    latency(size) = intercept + linear * size + quadratic * size ** 2

The coefficients are recovered from noisy measurements by a weighted
least-squares fit.  Measurements carry *multiplicative* noise, so their
relative (rather than absolute) error has constant variance; weighting each
observation by ``1 / latency ** 2`` turns the weighted residual into the
relative residual and balances the fit between the small-batch region (where
latency is only a few units) and the large-batch region (where it reaches
hundreds of units).  This matches the relative-error scoring directly and
prevents large batches from dominating the intercept estimate.

To keep the normal equations well conditioned even for the largest batches,
the feature vector is scaled by the largest observed batch size before
solving and the coefficients are converted back to the original units
afterwards, so the serialized model stays in plain latency-per-batch units.

Serialized form (15 bytes, well under the 20-byte ceiling):

    magic "BQ1" (3 bytes) + three signed big-endian 32-bit integers
    holding intercept, linear and quadratic at fixed-point scales.
"""

import struct

_MAGIC = b"BQ1"
_INTERCEPT_SCALE = 1000.0
_LINEAR_SCALE = 10000.0
_QUADRATIC_SCALE = 1000000.0
# Floor for the weighting denominator so non-positive readings stay finite.
_WEIGHT_FLOOR = 1e-9


def _solve3(matrix, vector):
    """Solve a 3x3 linear system by Gaussian elimination with partial pivoting.

    Returns ``None`` when the matrix is (numerically) singular.
    """
    n = 3
    rows = [matrix[i][:] + [vector[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(rows[r][col]))
        if abs(rows[pivot][col]) < 1e-14:
            return None
        rows[col], rows[pivot] = rows[pivot], rows[col]
        pivot_value = rows[col][col]
        for r in range(col + 1, n):
            factor = rows[r][col] / pivot_value
            if factor == 0.0:
                continue
            for k in range(col, n + 1):
                rows[r][k] -= factor * rows[col][k]
    solution = [0.0, 0.0, 0.0]
    for i in range(n - 1, -1, -1):
        remaining = rows[i][n]
        for j in range(i + 1, n):
            remaining -= rows[i][j] * solution[j]
        solution[i] = remaining / rows[i][i]
    return solution


def _fit(rows):
    """Weighted least squares for ``a + b*s + c*s**2`` on (size, latency).

    The per-observation weight is ``1 / latency**2``: with multiplicative
    measurement noise this minimizes relative residuals, giving the small and
    large batch regions equal influence on every coefficient.
    """
    count = len(rows)
    if count == 0:
        return 0.0, 0.0, 0.0
    largest = 0.0
    for size, _ in rows:
        if size > largest:
            largest = size
    if largest <= 0.0:
        # Every sample has size zero: only the intercept is identifiable.
        weight_sum = 0.0
        weighted_latency = 0.0
        for _, latency in rows:
            weight = 1.0 / (max(abs(latency), _WEIGHT_FLOOR) ** 2)
            weight_sum += weight
            weighted_latency += weight * latency
        return weighted_latency / weight_sum, 0.0, 0.0

    # Scaled weighted moments with x = size / largest in [0, 1], which keeps
    # the normal-equation matrix well conditioned regardless of batch range.
    m0 = m1 = m2 = m3 = m4 = 0.0
    rhs0 = rhs1 = rhs2 = 0.0
    for size, latency in rows:
        x = size / largest
        weight = 1.0 / (max(abs(latency), _WEIGHT_FLOOR) ** 2)
        wx = weight * x
        wx2 = weight * x * x
        m0 += weight
        m1 += wx
        m2 += wx2
        m3 += wx2 * x
        m4 += wx2 * x * x
        rhs0 += weight * latency
        rhs1 += wx * latency
        rhs2 += wx2 * latency

    solution = _solve3(
        [[m0, m1, m2], [m1, m2, m3], [m2, m3, m4]],
        [rhs0, rhs1, rhs2],
    )
    if solution is None:
        return rhs0 / m0, 0.0, 0.0
    scaled_intercept, scaled_linear, scaled_quadratic = solution
    return (
        scaled_intercept,
        scaled_linear / largest,
        scaled_quadratic / (largest * largest),
    )


def fit(samples):
    rows = [(float(size), float(latency)) for size, latency in samples]
    intercept, linear, quadratic = _fit(rows)
    return {
        "intercept": int(round(intercept * _INTERCEPT_SCALE)),
        "linear": int(round(linear * _LINEAR_SCALE)),
        "quadratic": int(round(quadratic * _QUADRATIC_SCALE)),
    }


def score(model, queries):
    intercept = model["intercept"] / _INTERCEPT_SCALE
    linear = model["linear"] / _LINEAR_SCALE
    quadratic = model["quadratic"] / _QUADRATIC_SCALE
    predictions = []
    for query in queries:
        size = float(query)
        value = intercept + linear * size + quadratic * size * size
        predictions.append(value if value > 0.0 else 0.0)
    return predictions


def serialize(model):
    return _MAGIC + struct.pack(
        ">iii",
        model["intercept"],
        model["linear"],
        model["quadratic"],
    )


def deserialize(data):
    if data[:3] != _MAGIC or len(data) != 15:
        raise ValueError("unsupported latency model")
    intercept, linear, quadratic = struct.unpack(">iii", data[3:15])
    return {"intercept": intercept, "linear": linear, "quadratic": quadratic}
