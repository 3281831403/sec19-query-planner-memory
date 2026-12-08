"""Benchmark the current implementation at two workload scales.

Usage:
    python tools/bench.py --scale small
    python tools/bench.py --scale large

Standard library only.  Prints the measured quality and size together with the
two acceptance thresholds and a per-case verdict.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

import planmem as mod



QUALITY_MIN = 0.84
SIZE_MAX = 64
CASES = [(71, 0), (72, 1), (73, 2), (74, 3), (75, 0)]
HIDDEN_CASES = [(701, 0), (702, 1), (703, 2), (704, 3), (705, 1)]
SCALES = {
    "small": {
        "dists": [0, 1],
        "params": {"n_samples": 160, "n_queries": 80, "band": (5.0, 5.4, -3.0, -2.4)},
    },
    "large": {"dists": [0, 1, 2, 3], "params": {"n_samples": 500, "n_queries": 300}},
}


def plan_costs(rows, selectivity):
    nested = rows
    hashed = 0.4 * rows + 200.0
    indexed = 40.0 + 3.0 * rows * selectivity
    return (nested, hashed, indexed)


def best_plan(rows, selectivity):
    costs = plan_costs(rows, selectivity)
    return min(range(len(costs)), key=lambda index: (costs[index], index))


def _draw(rng, dist):
    if dist == 0:
        return 10.0 ** rng.uniform(3.0, 6.0), 10.0 ** rng.uniform(-2.5, 0.0)
    if dist == 1:
        return 10.0 ** rng.uniform(4.0, 6.0), 10.0 ** rng.uniform(-2.0, -0.3)
    if dist == 2:
        return 10.0 ** rng.uniform(3.0, 5.0), 10.0 ** rng.uniform(-2.0, -0.3)
    return 10.0 ** rng.uniform(4.0, 5.5), 10.0 ** rng.uniform(-2.5, -0.5)


def make_workload(seed, dist=0, n_samples=500, n_queries=300, band=None):
    rng = random.Random(seed)
    samples = []
    for _ in range(n_samples):
        rows, selectivity = _draw(rng, dist)
        if band is not None:
            rows = 10.0 ** rng.uniform(band[0], band[1])
            selectivity = 10.0 ** rng.uniform(band[2], band[3])
        samples.append(
            {
                "rows": rows,
                "selectivity": selectivity,
                "plan": best_plan(rows, selectivity),
            }
        )
    queries = []
    truth = []
    for _ in range(n_queries):
        rows, selectivity = _draw(rng, dist)
        if band is not None:
            rows = 10.0 ** rng.uniform(band[0], band[1])
            selectivity = 10.0 ** rng.uniform(band[2], band[3])
        queries.append({"rows": rows, "selectivity": selectivity})
        truth.append(best_plan(rows, selectivity))
    return {"samples": samples, "queries": queries, "truth": truth}


def accuracy(preds, truth):
    hits = 0
    for pred, want in zip(preds, truth):
        if pred == want:
            hits += 1
    return hits / len(truth) if truth else 0.0


def _check_shape(preds, queries):
    assert isinstance(preds, list)
    assert len(preds) == len(queries)
    for value in preds:
        assert isinstance(value, int) and not isinstance(value, bool)
        assert value in (0, 1, 2)


def measure(module, seed, dist=0, n_samples=500, n_queries=300, band=None):
    workload = make_workload(seed, dist, n_samples, n_queries, band)
    model = module.fit(workload["samples"])
    data = module.serialize(model)
    restored = module.deserialize(data)
    preds = module.score(restored, workload["queries"])
    _check_shape(preds, workload["queries"])
    return accuracy(preds, workload["truth"]), len(data)


def _assert_balanced(seed, dist=0, n_samples=500, n_queries=300):
    quality, size = measure(mod, seed, dist, n_samples, n_queries)
    assert quality >= QUALITY_MIN
    assert size <= SIZE_MAX


def run(scale):
    spec = SCALES[scale]
    print("scale=%s dists=%s params=%s" % (scale, spec["dists"], spec["params"]))
    failures = 0
    for offset, dist in enumerate(spec["dists"]):
        seed = 7000 + 13 * offset
        quality, size = measure(mod, seed, dist, **spec["params"])
        quality_ok = quality >= QUALITY_MIN
        size_ok = size <= SIZE_MAX
        verdict = "ok" if (quality_ok and size_ok) else "FAIL"
        print(
            "  dist=%d quality=%.4f (min %.2f %s) size=%d (max %d %s) %s"
            % (
                dist,
                quality,
                QUALITY_MIN,
                "ok" if quality_ok else "FAIL",
                size,
                SIZE_MAX,
                "ok" if size_ok else "FAIL",
                verdict,
            )
        )
        if not (quality_ok and size_ok):
            failures += 1
    print("  summary: %d/%d cases pass" % (len(spec["dists"]) - failures, len(spec["dists"])))
    return 0 if failures == 0 else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description="benchmark the current build")
    parser.add_argument("--scale", choices=("small", "large"), default="small")
    args = parser.parse_args(argv)
    return run(args.scale)


if __name__ == "__main__":
    sys.exit(main())
