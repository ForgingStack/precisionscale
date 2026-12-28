#!/usr/bin/env python3
"""Public, fail-closed proof of PrecisionScale's core claims."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
from datetime import datetime, timezone
from decimal import Decimal
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from . import (
    __version__ as module_version,
    AdaptiveLinearLearner,
    DataParallelTrainer,
    LearnerConfig,
    Sample,
)
from .numerics import decimal_context, exact_sum


def make_regression(seed: int, count: int) -> list[Sample]:
    rng = random.Random(seed)
    result = []
    for _ in range(count):
        row = {index: Decimal(str(rng.uniform(-2, 2))) for index in range(3)}
        target = (
            Decimal(3) * row[0] - Decimal(2) * row[1]
            + Decimal("0.5") * row[2] + Decimal(10)
        )
        result.append(Sample(row, target))
    return result


def make_logistic(seed: int = 90210, count: int = 400) -> list[Sample]:
    rng = random.Random(seed)
    result = []
    for _ in range(count):
        row = {index: Decimal(str(rng.uniform(-2, 2))) for index in range(3)}
        target = int(Decimal(3) * row[0] - Decimal(2) * row[1]
                     + Decimal("0.5") * row[2] + Decimal("0.2") > 0)
        result.append(Sample(row, target))
    return result


def train(model: AdaptiveLinearLearner, samples: list[Sample], workers: int,
          epochs: int, batch_size: int = 100) -> None:
    with DataParallelTrainer(model, workers=workers) as trainer:
        for _ in range(epochs):
            trainer.fit(samples, batch_size=batch_size)


def state_hash(model: AdaptiveLinearLearner) -> str:
    state = json.dumps(model.to_dict(), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(state).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("precisionscale-receipt.json"))
    args = parser.parse_args()

    train_data = make_regression(20261228, 2000)
    test_data = make_regression(20261229, 500)

    def regression_model() -> AdaptiveLinearLearner:
        return AdaptiveLinearLearner(LearnerConfig(
            precision=50, max_precision=100, learning_rate="1.0"
        ))

    serial = regression_model()
    train(serial, train_data, workers=1, epochs=20)
    test_mse = serial.evaluate(test_data).mean_squared_error
    prediction = serial.predict({0: 1, 1: 0, 2: 0})

    parallel = regression_model()
    train(parallel, train_data, workers=2, epochs=20)
    serial_hash = state_hash(serial)
    parallel_hash = state_hash(parallel)

    logistic = AdaptiveLinearLearner(LearnerConfig(
        task="logistic", precision=50, max_precision=100, learning_rate="0.4"
    ))
    train(logistic, make_logistic(), workers=1, epochs=5)
    positive_features = {0: 1, 1: -1, 2: 1}
    negative_features = {0: -1, 1: 1, 2: -1}
    positive_probability = logistic.predict(positive_features)
    negative_probability = logistic.predict(negative_features)

    with decimal_context(80):
        retained = exact_sum([Decimal(1), Decimal("1e-60"), Decimal(-1)])
    naive_float = 0.0
    for value in (1.0, 1e-60, -1.0):
        naive_float += value

    checks = {
        "held_out_regression": test_mse < Decimal("0.05"),
        "known_answer_prediction": abs(prediction - 13) < Decimal("0.05"),
        "serial_parallel_identical": serial_hash == parallel_hash,
        "logistic_positive": positive_probability > Decimal("0.9")
        and logistic.predict_label(positive_features) == 1,
        "logistic_negative": negative_probability < Decimal("0.1")
        and logistic.predict_label(negative_features) == 0,
        "precision_retention": retained == Decimal("1e-60") and naive_float == 0.0,
    }
    try:
        package_version = version("precisionscale")
        version_source = "installed_package_metadata"
    except PackageNotFoundError:
        package_version = module_version
        version_source = "package_module_source_tree"

    receipt = {
        "schema_version": 1,
        "package": "precisionscale",
        "package_version": package_version,
        "version_source": version_source,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "regression": {
            "formula": "3*x0 - 2*x1 + 0.5*x2 + 10",
            "constant_feature_used": False,
            "training_samples": len(train_data),
            "held_out_samples": len(test_data),
            "epochs": 20,
            "batch_size": 100,
            "learning_rate": "1.0",
            "precision_digits": 50,
            "test_mse": str(test_mse),
            "prediction_at_x0_1_x1_0_x2_0": str(prediction),
            "true_answer": "13",
            "learned_bias": str(serial.bias),
        },
        "parallel": {
            "workers": [1, 2],
            "serial_state_sha256": serial_hash,
            "parallel_state_sha256": parallel_hash,
        },
        "logistic": {
            "examples_per_epoch": 400,
            "epochs": 5,
            "positive_probability": str(positive_probability),
            "negative_probability": str(negative_probability),
        },
        "precision_demonstration": {
            "decimal_digits": 80,
            "exact_aggregation_result": str(retained),
            "naive_float64_result": naive_float,
        },
        "checks": checks,
        "all_passed": all(checks.values()),
        "scope": (
            "This receipt verifies one reproducible synthetic workload and specific numerical "
            "properties. It does not prove universal accuracy, safety, or superiority."
        ),
    }
    args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    if not receipt["all_passed"]:
        raise SystemExit("one or more public proof checks failed")


if __name__ == "__main__":
    main()
