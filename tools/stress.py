"""Stress validation across seeds and profiles, with per-regime breakdown.

Run from repo root:  python3 -I tools/stress.py
Standard library only. Imports the shipped package through src/.
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import batchlat as mod

INTERCEPT = 2.0
LINEAR = 0.35
QUADRATIC = 0.0025
QUALITY_MIN = 0.92
SIZE_MAX = 20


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
    return samples, asks


def quality_of(preds, wants):
    if not wants:
        return 1.0
    total = 0.0
    for pred, want in zip(preds, wants):
        scale = max(float(want), 1e-9)
        total += max(0.0, 1.0 - min(1.0, abs(pred - want) / scale))
    return total / len(wants)


PROFILES = ("base", "small_batches", "mid_batches", "large_batches", "sparse", "noisy_measurements")


def main():
    overall_worst = 1.0
    failures = []
    sizes = set()
    for profile in PROFILES:
        regime_quality = {"small": [], "large": [], "all": []}
        for seed in range(1900, 1960):
            samples, asks = make_workload(seed, profile=profile)
            model = mod.fit(samples)
            data = mod.serialize(model)
            restored = mod.deserialize(data)
            preds = list(mod.score(restored, asks))
            wants = [true_latency(s) for s in asks]
            q_all = quality_of(preds, wants)
            max_size = max(asks) if asks else 1
            mid = max_size // 2
            small = [(p, w) for p, w, s in zip(preds, wants, asks) if s <= mid]
            large = [(p, w) for p, w, s in zip(preds, wants, asks) if s > mid]
            q_small = quality_of([p for p, _ in small], [w for _, w in small])
            q_large = quality_of([p for p, _ in large], [w for _, w in large])
            regime_quality["all"].append(q_all)
            regime_quality["small"].append(q_small)
            regime_quality["large"].append(q_large)
            sizes.add(len(data))
            if q_all < QUALITY_MIN or len(data) > SIZE_MAX:
                failures.append((profile, seed, q_all, len(data)))
            overall_worst = min(overall_worst, q_all)
        print("%-18s all[min=%.4f avg=%.4f] small[min=%.4f] large[min=%.4f]"
              % (profile, min(regime_quality["all"]),
                 sum(regime_quality["all"]) / len(regime_quality["all"]),
                 min(regime_quality["small"]),
                 min(regime_quality["large"])))
    print()
    print("serialized sizes observed:", sorted(sizes))
    print("worst quality over 60 profile/seed combos: %.4f (floor %.2f)"
          % (overall_worst, QUALITY_MIN))
    print("hard-limit failures:", failures if failures else "none")

    # Determinism: repeated fits serialize identically.
    samples, asks = make_workload(7777)
    d1 = mod.serialize(mod.fit(samples))
    d2 = mod.serialize(mod.fit(samples))
    assert d1 == d2, "serialization must be deterministic"
    print("determinism: OK (%d bytes)" % len(d1))

    # Edge cases must not crash and must produce non-negative finite numbers.
    for edge in ([], [(0, 2.0)], [(5, 12.0)], [(0, 2.0), (0, 2.1)]):
        model = mod.fit(edge)
        data = mod.deserialize(mod.serialize(model))
        preds = list(mod.score(data, [0, 1, 10, 256]))
        assert len(preds) == 4
        assert all(isinstance(p, float) and p >= 0.0 and p == p for p in preds), edge
    print("edge cases (empty / single-size / zero-size-only): OK")


if __name__ == "__main__":
    main()
