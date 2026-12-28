from decimal import Decimal
import unittest

from precisionscale import AdaptiveLinearLearner, DataParallelTrainer, LearnerConfig, Sample


def samples(count=48):
    result = []
    for index in range(count):
        x = Decimal(index % 13 - 6) / 3
        z = Decimal(index % 5 - 2) / 4
        result.append(Sample({0: x, 3: z, 8: Decimal("0.5")}, 2 * x - z + 1))
    return result


class ParallelTests(unittest.TestCase):
    def test_worker_count_does_not_change_state(self) -> None:
        batch = samples()
        serial = AdaptiveLinearLearner(LearnerConfig(precision=55, learning_rate="0.1"))
        serial.learn_batch(batch)
        for workers in (2, 3):
            parallel = AdaptiveLinearLearner(LearnerConfig(precision=55, learning_rate="0.1"))
            with DataParallelTrainer(parallel, workers=workers) as trainer:
                trainer.learn_batch(batch)
            self.assertEqual(parallel.to_dict(), serial.to_dict())

    def test_streaming_fit_matches_serial_batches(self) -> None:
        data = samples(36)
        serial = AdaptiveLinearLearner(LearnerConfig(precision=40))
        with DataParallelTrainer(serial, workers=1) as trainer:
            trainer.fit(data, batch_size=10)
        parallel = AdaptiveLinearLearner(LearnerConfig(precision=40))
        with DataParallelTrainer(parallel, workers=2) as trainer:
            reports = trainer.fit(data, batch_size=10)
        self.assertEqual(len(reports), 4)
        self.assertEqual(parallel.to_dict(), serial.to_dict())

    def test_invalid_parallel_arguments(self) -> None:
        model = AdaptiveLinearLearner()
        with self.assertRaises(ValueError):
            DataParallelTrainer(model, workers=0)
        with DataParallelTrainer(model) as trainer:
            with self.assertRaises(ValueError):
                trainer.fit([], batch_size=0)


if __name__ == "__main__":
    unittest.main()
