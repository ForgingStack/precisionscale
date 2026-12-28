#!/usr/bin/env python3
"""Reproducible microbenchmark; no claim beyond the measured workload."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import statistics
import time
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from precisionscale import (
    AdaptiveLinearLearner,
    DataParallelTrainer,
    LearnerConfig,
    Sample,
)
from precisionscale.numerics import decimal_context, exact_sum


def make_data(samples: int, features: int, nonzero: int, seed: int = 20261228):
    if nonzero > features:
        raise ValueError("nonzero cannot exceed features")
    rng = random.Random(seed)
    coefficients = [Decimal(str(rng.uniform(-1.5, 1.5))) for _ in range(features)]
    result = []
    for _ in range(samples):
        active = sorted(rng.sample(range(features), nonzero))
        row = {index: Decimal(str(rng.uniform(-1, 1))) for index in active}
        noise = Decimal(str(rng.gauss(0, 0.01)))
        target = Decimal("0.8") + noise
        for index, value in row.items():
            target += coefficients[index] * value
        result.append(Sample(row, target))
    return result


def state_digest(model: AdaptiveLinearLearner) -> str:
    encoded = json.dumps(model.to_dict(), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def run_training(data, workers: int, epochs: int, batch_size: int, precision: int):
    model = AdaptiveLinearLearner(LearnerConfig(
        precision=precision,
        max_precision=precision * 2,
        learning_rate="0.2",
    ))
    started = time.perf_counter()
    with DataParallelTrainer(model, workers=workers) as trainer:
        for _ in range(epochs):
            trainer.fit(data, batch_size=batch_size)
    elapsed = time.perf_counter() - started
    evaluation = model.evaluate(data)
    return {
        "workers": workers,
        "elapsed_seconds": elapsed,
        "examples_per_second": len(data) * epochs / elapsed,
        "evaluation_loss": str(evaluation.loss),
        "evaluation_mse": str(evaluation.mean_squared_error),
        "final_precision_digits": model.config.precision,
        "state_sha256": state_digest(model),
    }


def precision_demonstration() -> dict[str, object]:
    with decimal_context(80):
        retained = exact_sum([Decimal(1), Decimal("1e-60"), Decimal(-1)])
    naive = 0.0
    for value in (1.0, 1e-60, -1.0):
        naive += value
    return {
        "decimal_digits": 80,
        "exact_aggregation_result": str(retained),
        "naive_float64_result": naive,
        "passed": retained == Decimal("1e-60") and naive == 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=1200)
    parser.add_argument("--features", type=int, default=24)
    parser.add_argument("--nonzero", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--precision", type=int, default=50)
    parser.add_argument("--workers", default="1,2")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("benchmark-results.json"))
    args = parser.parse_args()
    if min(args.samples, args.features, args.nonzero, args.epochs, args.batch_size,
           args.repeats) < 1:
        parser.error("all workload sizes must be positive")
    worker_counts = sorted(set(int(value) for value in args.workers.split(",")))
    if any(value < 1 for value in worker_counts):
        parser.error("worker counts must be positive")
    data = make_data(args.samples, args.features, args.nonzero)
    trials = []
    for workers in worker_counts:
        for repeat in range(args.repeats):
            trial = run_training(data, workers, args.epochs, args.batch_size, args.precision)
            trial["repeat"] = repeat
            trials.append(trial)
    reference_hash = trials[0]["state_sha256"]
    for trial in trials:
        trial["matches_reference_state"] = trial["state_sha256"] == reference_hash
    runs = []
    for workers in worker_counts:
        group = [trial for trial in trials if trial["workers"] == workers]
        runs.append({
            "workers": workers,
            "repeats": args.repeats,
            "median_elapsed_seconds": statistics.median(
                trial["elapsed_seconds"] for trial in group
            ),
            "median_examples_per_second": statistics.median(
                trial["examples_per_second"] for trial in group
            ),
            "min_examples_per_second": min(trial["examples_per_second"] for trial in group),
            "max_examples_per_second": max(trial["examples_per_second"] for trial in group),
            "evaluation_loss": group[0]["evaluation_loss"],
            "evaluation_mse": group[0]["evaluation_mse"],
            "final_precision_digits": group[0]["final_precision_digits"],
            "state_sha256": group[0]["state_sha256"],
            "matches_reference_state": all(trial["matches_reference_state"] for trial in group),
        })
    results = {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
        },
        "workload": {
            "samples": args.samples,
            "features": args.features,
            "nonzero_features_per_sample": args.nonzero,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "precision_digits": args.precision,
            "repeats_per_worker_count": args.repeats,
            "seed": 20261228,
        },
        "runs": runs,
        "trials": trials,
        "precision_demonstration": precision_demonstration(),
        "interpretation": (
            "Measurements apply only to this synthetic sparse-regression workload and host. "
            "Process startup can outweigh parallel gains. Matching hashes establish numerical "
            "equivalence, not predictive superiority over other algorithms."
        ),
    }
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))
    if not all(run["matches_reference_state"] for run in runs):
        raise SystemExit("serial/parallel state mismatch")
    if not results["precision_demonstration"]["passed"]:
        raise SystemExit("precision demonstration failed")


if __name__ == "__main__":
    main()
