from decimal import Decimal
import json
from pathlib import Path
import tempfile
import unittest

from precisionscale import AdaptiveLinearLearner, LearnerConfig, Sample, Task
from precisionscale.model import (
    LostUpdateError,
    ModelSnapshot,
    RawGradient,
)


def regression_samples():
    return [Sample({0: Decimal(x)}, Decimal(2 * x + 1)) for x in range(-5, 6)]


class ConvergenceTests(unittest.TestCase):
    def test_regression_converges_with_builtin_intercept_and_no_constant_feature(self) -> None:
        model = AdaptiveLinearLearner(LearnerConfig(
            task=Task.REGRESSION, precision=45, max_precision=80, learning_rate="0.5"
        ))
        samples = regression_samples()
        initial = model.evaluate(samples).mean_squared_error
        for _ in range(60):
            model.learn_batch(samples)
        final = model.evaluate(samples)
        self.assertLess(final.mean_squared_error, Decimal("0.001"))
        self.assertLess(final.mean_squared_error, initial)
        self.assertLess(abs(model.weights[0] - 2), Decimal("0.03"))
        self.assertLess(abs(model.bias - 1), Decimal("0.03"))
        self.assertEqual(set(model.weights), {0})

    def test_intercept_only_model_learns_constant_target(self) -> None:
        model = AdaptiveLinearLearner(LearnerConfig(
            task=Task.REGRESSION, precision=45, max_precision=100, learning_rate="1.0"
        ))
        samples = [Sample({}, 13)]
        for _ in range(160):
            model.learn_batch(samples)
        self.assertLess(abs(model.predict({}) - 13), Decimal("0.5"))
        self.assertEqual(model.weights, {})

    def test_logistic_converges_and_predicts_labels(self) -> None:
        samples = []
        for x in range(-10, 11):
            samples.append(Sample({0: Decimal(x) / 4, 1: Decimal(1)}, int(x > 0)))
        model = AdaptiveLinearLearner(LearnerConfig(
            task=Task.LOGISTIC, precision=45, max_precision=80, learning_rate="0.3"
        ))
        initial = model.evaluate(samples).loss
        for _ in range(50):
            model.learn_batch(samples)
        evaluation = model.evaluate(samples)
        self.assertEqual(evaluation.accuracy, Decimal(1))
        self.assertLess(evaluation.loss, initial)
        self.assertEqual(model.predict_label({0: 2, 1: 1}), 1)
        self.assertEqual(model.predict_label({0: -2, 1: 1}), 0)

    def test_repeated_runs_are_identical(self) -> None:
        def run():
            model = AdaptiveLinearLearner(LearnerConfig(precision=35, learning_rate="0.15"))
            for _ in range(10):
                model.learn_batch(regression_samples())
            return model.to_dict()
        self.assertEqual(run(), run())

    def test_feature_insertion_order_does_not_change_result(self) -> None:
        first = AdaptiveLinearLearner(LearnerConfig(precision=40))
        second = AdaptiveLinearLearner(LearnerConfig(precision=40))
        first.learn_one({0: "1.2", 1: "-3.4", 2: "5.6"}, "2.3")
        second.learn_one({2: "5.6", 1: "-3.4", 0: "1.2"}, "2.3")
        self.assertEqual(first.to_dict(), second.to_dict())


class PrecisionTests(unittest.TestCase):
    @staticmethod
    def tiny_raw_gradient() -> RawGradient:
        raw = RawGradient.empty(1000)
        raw.feature_sums[0] = raw.feature_sums.get(0, type(raw.bias_sum)(1000))
        raw.feature_sums[0].add("1e-12")
        raw.loss_sum.add(0)
        raw.total_weight.add(1)
        raw.sample_count = 1
        return raw

    def test_prepare_detects_lost_accumulator_update(self) -> None:
        config = LearnerConfig(precision=10, max_precision=30)
        snapshot = ModelSnapshot(config, {0: Decimal(1)}, {0: Decimal("1e-10")},
                                 Decimal(0), Decimal(0), 0)
        from precisionscale.model import BatchGradient
        gradient = BatchGradient({0: Decimal("1e-12")}, Decimal(0), Decimal(0), Decimal(1), 1)
        self.assertGreater(AdaptiveLinearLearner._prepare_update(snapshot, gradient).lost_updates, 0)
        high_config = LearnerConfig(precision=30, max_precision=30)
        high_snapshot = ModelSnapshot(high_config, snapshot.weights, snapshot.accumulators,
                                      Decimal(0), Decimal(0), 0)
        self.assertEqual(AdaptiveLinearLearner._prepare_update(high_snapshot, gradient).lost_updates, 0)

    def test_batch_automatically_escalates_and_is_atomic(self) -> None:
        model = AdaptiveLinearLearner(LearnerConfig(precision=10, max_precision=30))
        model.weights = {0: Decimal(1)}
        model.accumulators = {0: Decimal("1e-10")}
        report = model.learn_batch(
            [Sample({0: 0}, 0)], gradient_computer=lambda _s, _b: self.tiny_raw_gradient()
        )
        self.assertGreater(report.precision_after, report.precision_before)
        self.assertEqual(report.precision_escalations, 1)
        self.assertGreater(model.accumulators[0], Decimal("1e-10"))

    def test_strict_mode_raises_at_precision_limit(self) -> None:
        model = AdaptiveLinearLearner(LearnerConfig(precision=10, max_precision=10))
        model.weights = {0: Decimal(1)}
        model.accumulators = {0: Decimal("1e-10")}
        before = model.to_dict()
        with self.assertRaises(LostUpdateError):
            model.learn_batch(
                [Sample({0: 0}, 0)], gradient_computer=lambda _s, _b: self.tiny_raw_gradient()
            )
        self.assertEqual(model.to_dict(), before)

    def test_non_strict_mode_reports_lost_updates(self) -> None:
        model = AdaptiveLinearLearner(LearnerConfig(
            precision=10, max_precision=10, strict_numerics=False
        ))
        model.weights = {0: Decimal(1)}
        model.accumulators = {0: Decimal("1e-10")}
        report = model.learn_batch(
            [Sample({0: 0}, 0)], gradient_computer=lambda _s, _b: self.tiny_raw_gradient()
        )
        self.assertGreater(report.lost_updates_at_limit, 0)

    def test_weighted_evaluation_uses_total_weight(self) -> None:
        model = AdaptiveLinearLearner(LearnerConfig(task=Task.LOGISTIC))
        model.bias = Decimal("100")  # Both examples predict class 1.
        evaluation = model.evaluate([
            Sample({0: 0}, 1, 3),
            Sample({0: 0}, 0, 1),
        ])
        self.assertEqual(evaluation.accuracy, Decimal("0.75"))
        self.assertLess(abs(evaluation.mean_squared_error - Decimal("0.25")), Decimal("1e-30"))


class CheckpointTests(unittest.TestCase):
    def test_round_trip_is_exact(self) -> None:
        model = AdaptiveLinearLearner(LearnerConfig(precision=45))
        model.learn_batch(regression_samples())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            digest = model.save(path)
            self.assertEqual(len(digest), 64)
            restored = AdaptiveLinearLearner.load(path)
            self.assertEqual(restored.to_dict(), model.to_dict())

    def test_checksum_detects_tampering(self) -> None:
        model = AdaptiveLinearLearner()
        model.learn_one({0: 1}, 1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            model.save(path)
            payload = json.loads(path.read_text())
            payload["state"]["bias"] = "999"
            path.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "checksum"):
                AdaptiveLinearLearner.load(path)


class ValidationTests(unittest.TestCase):
    def test_invalid_targets_and_features(self) -> None:
        logistic = AdaptiveLinearLearner(LearnerConfig(task=Task.LOGISTIC))
        with self.assertRaises(ValueError):
            logistic.learn_one({0: 1}, 2)
        regression = AdaptiveLinearLearner()
        with self.assertRaises(ValueError):
            regression.learn_one({-1: 1}, 2)
        with self.assertRaises(ValueError):
            regression.learn_one({0: "NaN"}, 2)

    def test_zero_weight_batch_is_rejected(self) -> None:
        model = AdaptiveLinearLearner()
        with self.assertRaises(ValueError):
            model.learn_batch([Sample({0: 1}, 1, 0)])

    def test_invalid_configuration(self) -> None:
        with self.assertRaises(ValueError):
            LearnerConfig(learning_rate=0)
        with self.assertRaises(ValueError):
            LearnerConfig(precision=20, max_precision=10)


if __name__ == "__main__":
    unittest.main()
