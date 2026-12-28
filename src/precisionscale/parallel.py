"""Deterministic, single-host, process-parallel batch training."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from typing import Iterable, Sequence

from .model import (
    AdaptiveLinearLearner,
    ModelSnapshot,
    RawGradient,
    Sample,
    TrainingReport,
    compute_raw_gradient,
)


def _compute_shard(snapshot: ModelSnapshot, samples: Sequence[Sample]) -> RawGradient:
    return compute_raw_gradient(snapshot, samples)


def _shards(samples: Sequence[Sample], workers: int) -> list[Sequence[Sample]]:
    count = min(workers, len(samples))
    quotient, remainder = divmod(len(samples), count)
    result: list[Sequence[Sample]] = []
    start = 0
    for index in range(count):
        size = quotient + int(index < remainder)
        result.append(samples[start:start + size])
        start += size
    return result


class DataParallelTrainer:
    """Synchronous data parallelism with exact cross-shard aggregation.

    Results are independent of worker count because workers emit per-shard exact
    accumulators and the coordinator merges them without intermediate rounding.
    This implementation scales across local processes, not across a network cluster.
    """

    def __init__(self, model: AdaptiveLinearLearner, workers: int = 2) -> None:
        if workers < 1:
            raise ValueError("workers must be positive")
        self.model = model
        self.workers = workers
        self._executor: ProcessPoolExecutor | None = None

    def _compute(self, snapshot: ModelSnapshot, samples: Sequence[Sample]) -> RawGradient:
        shards = _shards(samples, self.workers)
        if self.workers == 1 or len(shards) == 1:
            return compute_raw_gradient(snapshot, samples)
        if self._executor is None:
            self._executor = ProcessPoolExecutor(max_workers=self.workers)
        partials = list(self._executor.map(_compute_shard, repeat(snapshot), shards))
        combined = RawGradient.empty(snapshot.config.max_alignment_digits)
        for partial in partials:
            combined.merge(partial)
        return combined

    def learn_batch(self, samples: Sequence[Sample]) -> TrainingReport:
        return self.model.learn_batch(samples, gradient_computer=self._compute)

    def fit(self, samples: Iterable[Sample], batch_size: int = 128) -> list[TrainingReport]:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        reports: list[TrainingReport] = []
        batch: list[Sample] = []
        for sample in samples:
            batch.append(sample)
            if len(batch) == batch_size:
                reports.append(self.learn_batch(batch))
                batch = []
        if batch:
            reports.append(self.learn_batch(batch))
        return reports

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None

    def __enter__(self) -> DataParallelTrainer:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
