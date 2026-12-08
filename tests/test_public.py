"""Public acceptance tests for sec19-inferbatch-latency-throughput.

Every test builds its own deterministic workload, fits the model, serializes
it, restores it, scores through the restored copy and then asserts the two
objectives together: the quality floor and the serialized size ceiling.
"""

import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import batchlat as mod

QUALITY_MIN = 0.92
SIZE_MAX = 20

import math
import random

INTERCEPT = 2.0
LINEAR = 0.35
QUADRATIC = 0.0025


def true_latency(size):
    return INTERCEPT + LINEAR * size + QUADRATIC * size * size


def make_workload(seed, rows=360, queries=80, noise=0.015, max_size=256, profile="base"):
    rnd = random.Random(seed)
    if profile == "small_batches":
        max_size = 24
    elif profile == "mid_batches":
        max_size = 192
    elif profile == "large_batches":
        max_size = 480
    elif profile == "sparse":
        rows = max(70, rows // 4)
    elif profile == "noisy_measurements":
        noise = noise * 2.0
    samples = []
    for _ in range(rows):
        size = rnd.randrange(0, max_size + 1)
        measured = true_latency(size) * (1.0 + rnd.uniform(-noise, noise))
        samples.append((size, measured))
    asks = []
    for _ in range(queries):
        if rnd.random() < 0.75:
            asks.append(rnd.randrange(0, max_size + 1))
        else:
            asks.append(rnd.choice([0, 1, 2, max_size // 2, max_size]))
    truth = [true_latency(size) for size in asks]
    return {"samples": samples, "queries": asks, "truth": truth}


def quality_of(preds, truth):
    if not truth:
        return 0.0
    total = 0.0
    for pred, want in zip(preds, truth):
        try:
            value = float(pred)
        except (TypeError, ValueError):
            value = 0.0
        if value != value:
            value = 0.0
        scale = max(float(want), 1e-9)
        total += max(0.0, 1.0 - min(1.0, abs(value - want) / scale))
    return total / len(truth)


PRED_KIND = "latency"


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def check_shape(preds, queries):
    assert len(preds) == len(queries), "score must answer every query"
    for pred in preds:
        if PRED_KIND == "count":
            assert isinstance(pred, int) and not isinstance(pred, bool) and pred >= 0
        elif PRED_KIND == "cell":
            if pred is None:
                continue
            assert len(pred) == 3
            assert all(isinstance(item, int) and not isinstance(item, bool) for item in pred)
        elif PRED_KIND == "frequency":
            assert _is_number(pred) and 0.0 <= float(pred) <= 1.0
        elif PRED_KIND == "flag":
            assert isinstance(pred, bool)
        elif PRED_KIND == "label":
            assert isinstance(pred, int) and not isinstance(pred, bool) and 0 <= pred < 4
        elif PRED_KIND == "latency":
            assert _is_number(pred) and float(pred) >= 0.0
        elif PRED_KIND == "vector8":
            assert len(pred) == 8
            assert all(_is_number(item) for item in pred)
        elif PRED_KIND == "decision":
            assert pred in (0, 1) and not isinstance(pred, bool)
        elif PRED_KIND == "score":
            assert _is_number(pred)
        elif PRED_KIND == "ranking":
            assert len(pred) <= 5
            assert all(isinstance(item, int) and not isinstance(item, bool) for item in pred)
            assert len(set(pred)) == len(pred)
        else:
            raise AssertionError("unknown prediction kind: %r" % (PRED_KIND,))


def evaluate(seed, **kwargs):
    workload = make_workload(seed, **kwargs)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = list(mod.score(restored, workload["queries"]))
    check_shape(preds, workload["queries"])
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, **kwargs):
    quality, size = evaluate(seed, **kwargs)
    assert quality >= QUALITY_MIN, "quality %.4f below %.2f for seed %s" % (quality, QUALITY_MIN, seed)
    assert size <= SIZE_MAX, "size %d above %d for seed %s" % (size, SIZE_MAX, seed)
    return quality, size


def test_latency_model_baseline():
    assert_balanced(1951, rows=360, queries=80)


def test_mid_batch_regime():
    assert_balanced(1952, rows=300, queries=70, profile='mid_batches')


def test_large_batch_regime():
    assert_balanced(1953, rows=360, queries=80, profile='large_batches')


def test_roundtrip_coefficients():
    workload = make_workload(1954, rows=340, queries=80)
    first = mod.fit(workload["samples"])
    second = mod.fit(workload["samples"])
    data_first = mod.serialize(first)
    data_second = mod.serialize(second)
    assert data_first == data_second, "serialization must be deterministic"
    preds = list(mod.score(mod.deserialize(data_first), workload["queries"]))
    again = list(mod.score(mod.deserialize(data_second), workload["queries"]))
    assert preds == again, "restored models must score identically"
    check_shape(preds, workload["queries"])
    quality = quality_of(preds, workload["truth"])
    assert quality >= QUALITY_MIN, "quality %.4f below %.2f" % (quality, QUALITY_MIN)
    assert len(data_first) <= SIZE_MAX, "size %d above %d" % (len(data_first), SIZE_MAX)
    assert len(preds) == len(workload["queries"])


def test_noisy_measurements():
    assert_balanced(1955, rows=420, queries=90, profile='noisy_measurements')

