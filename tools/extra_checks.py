"""Extra robustness checks beyond the public test matrix.

Run from repo root:  python3 -I tools/extra_checks.py
Standard library only.
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import batchlat as mod

INTERCEPT = 2.0
LINEAR = 0.35
QUADRATIC = 0.0025


def true_latency(size):
    return INTERCEPT + LINEAR * size + QUADRATIC * size * size


def quality_of(preds, wants):
    total = 0.0
    for pred, want in zip(preds, wants):
        scale = max(float(want), 1e-9)
        total += max(0.0, 1.0 - min(1.0, abs(pred - want) / scale))
    return total / len(wants)


def run_case(seed, rows, queries, noise, max_size, cap=None):
    rnd = random.Random(seed)
    samples = []
    for _ in range(rows):
        size = rnd.randrange(0, max_size + 1)
        measured = true_latency(size) * (1.0 + rnd.uniform(-noise, noise))
        samples.append((size, measured))
    asks = [rnd.randrange(0, (cap or max_size) + 1) for _ in range(queries)]
    data = mod.serialize(mod.fit(samples))
    restored = mod.deserialize(data)
    preds = list(mod.score(restored, asks))
    wants = [true_latency(s) for s in asks]
    return quality_of(preds, wants), len(data)


def main():
    print("== wide seed sweep, every public profile ==")
    profiles = {
        "base": dict(rows=360, queries=80, noise=0.015, max_size=256),
        "mid": dict(rows=300, queries=70, noise=0.015, max_size=192),
        "large": dict(rows=360, queries=80, noise=0.015, max_size=480),
        "noisy": dict(rows=420, queries=90, noise=0.030, max_size=256),
        "sparse": dict(rows=90, queries=80, noise=0.015, max_size=256),
    }
    overall_worst = 1.0
    for name, kw in profiles.items():
        worst = 1.0
        for seed in range(1, 201):
            q, size = run_case(seed, **kw)
            assert size <= 20
            worst = min(worst, q)
            overall_worst = min(overall_worst, q)
        print("  %-6s worst over 200 seeds: %.4f" % (name, worst))
    print("  GLOBAL WORST: %.4f (floor 0.92)" % overall_worst)

    print("== extreme noise (10%% multiplicative) ==")
    q, size = run_case(42, rows=500, queries=100, noise=0.10, max_size=256)
    print("  quality=%.4f size=%d" % (q, size))

    print("== tiny sample counts ==")
    for rows in (3, 5, 10, 20):
        q, size = run_case(7, rows=rows, queries=60, noise=0.015, max_size=256)
        print("  rows=%3d quality=%.4f size=%d" % (rows, q, size))

    print("== queries beyond training range (train <=128, ask up to 300) ==")
    q, size = run_case(99, rows=300, queries=100, noise=0.015, max_size=128, cap=300)
    print("  quality=%.4f size=%d (extrapolation)" % (q, size))

    print("== very small batches only (max 8) ==")
    q, size = run_case(11, rows=200, queries=60, noise=0.015, max_size=8)
    print("  quality=%.4f size=%d" % (q, size))

    print("== malformed blob rejected ==")
    try:
        mod.deserialize(b"XX" + b"\x00" * 12)
        raise SystemExit("FAIL: bad magic accepted")
    except ValueError:
        print("  bad magic raises ValueError: OK")

    print("== roundtrip coefficient values at truth scale ==")
    rnd = random.Random(1951)
    samples = [(s, true_latency(s)) for s in range(0, 257)]  # noiseless fit
    model = mod.deserialize(mod.serialize(mod.fit(samples)))
    a = model["intercept"] / 1000.0
    b = model["linear"] / 10000.0
    c = model["quadratic"] / 1000000.0
    print("  recovered a=%.4f (true 2.0)  b=%.5f (true 0.35)  c=%.7f (true 0.0025)"
          % (a, b, c))


if __name__ == "__main__":
    main()
