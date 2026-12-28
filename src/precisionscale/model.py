"""Arbitrary-precision online linear learning with exact batch aggregation."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, replace
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Callable, Mapping, Sequence

from .numerics import (
    DecimalLike,
    ExactDecimalAccumulator,
    as_decimal,
    decimal_context,
    logistic_loss,
    sigmoid,
)

FORMAT_VERSION = 1


class Task(str, Enum):
    REGRESSION = "regression"
    LOGISTIC = "logistic"


class LostUpdateError(ArithmeticError):
    """Raised when an update is lost at the configured maximum precision."""


@dataclass(frozen=True, slots=True)
class Sample:
    features: Mapping[int, DecimalLike]
    target: DecimalLike
    weight: DecimalLike = Decimal(1)


@dataclass(frozen=True, slots=True)
class LearnerConfig:
    task: Task = Task.REGRESSION
    precision: int = 50
    max_precision: int = 200
    learning_rate: DecimalLike = "0.1"
    l2: DecimalLike = Decimal(0)
    adaptive_precision: bool = True
    strict_numerics: bool = True
    max_alignment_digits: int = 100_000

    def __post_init__(self) -> None:
        object.__setattr__(self, "task", Task(self.task))
        if self.precision < 2 or self.max_precision < self.precision:
            raise ValueError("require 2 <= precision <= max_precision")
        if as_decimal(self.learning_rate) <= 0:
            raise ValueError("learning_rate must be positive")
        if as_decimal(self.l2) < 0:
            raise ValueError("l2 cannot be negative")
        if self.max_alignment_digits < 1:
            raise ValueError("max_alignment_digits must be positive")

    def to_dict(self) -> dict[str, object]:
        return {
            "task": self.task.value,
            "precision": self.precision,
            "max_precision": self.max_precision,
            "learning_rate": str(as_decimal(self.learning_rate)),
            "l2": str(as_decimal(self.l2)),
            "adaptive_precision": self.adaptive_precision,
            "strict_numerics": self.strict_numerics,
            "max_alignment_digits": self.max_alignment_digits,
        }


@dataclass(frozen=True, slots=True)
class TrainingReport:
    samples: int
    loss: Decimal
    precision_before: int
    precision_after: int
    precision_escalations: int
    lost_updates_at_limit: int


@dataclass(frozen=True, slots=True)
class Evaluation:
    samples: int
    loss: Decimal
    mean_squared_error: Decimal
    accuracy: Decimal | None


@dataclass(frozen=True, slots=True)
class ModelSnapshot:
    config: LearnerConfig
    weights: Mapping[int, Decimal]
    accumulators: Mapping[int, Decimal]
    bias: Decimal
    bias_accumulator: Decimal
    samples_seen: int


@dataclass(slots=True)
class RawGradient:
    feature_sums: dict[int, ExactDecimalAccumulator]
    bias_sum: ExactDecimalAccumulator
    loss_sum: ExactDecimalAccumulator
    total_weight: ExactDecimalAccumulator
    sample_count: int
    max_alignment_digits: int

    @classmethod
    def empty(cls, max_alignment_digits: int) -> RawGradient:
        return cls({}, ExactDecimalAccumulator(max_alignment_digits),
                   ExactDecimalAccumulator(max_alignment_digits),
                   ExactDecimalAccumulator(max_alignment_digits), 0,
                   max_alignment_digits)

    def merge(self, other: RawGradient) -> None:
        if self.max_alignment_digits != other.max_alignment_digits:
            raise ValueError("gradient alignment guards differ")
        for index, accumulator in other.feature_sums.items():
            target = self.feature_sums.setdefault(
                index, ExactDecimalAccumulator(self.max_alignment_digits)
            )
            target.merge(accumulator)
        self.bias_sum.merge(other.bias_sum)
        self.loss_sum.merge(other.loss_sum)
        self.total_weight.merge(other.total_weight)
        self.sample_count += other.sample_count


@dataclass(frozen=True, slots=True)
class BatchGradient:
    features: Mapping[int, Decimal]
    bias: Decimal
    loss: Decimal
    total_weight: Decimal
    sample_count: int


@dataclass(slots=True)
class _PreparedUpdate:
    weights: dict[int, Decimal]
    accumulators: dict[int, Decimal]
    bias: Decimal
    bias_accumulator: Decimal
    lost_updates: int


GradientComputer = Callable[[ModelSnapshot, Sequence[Sample]], RawGradient]


def _validate_sample(sample: Sample, task: Task) -> tuple[Decimal, Decimal]:
    target = as_decimal(sample.target)
    weight = as_decimal(sample.weight)
    if weight < 0:
        raise ValueError("sample weight cannot be negative")
    if task is Task.LOGISTIC and not Decimal(0) <= target <= Decimal(1):
        raise ValueError("logistic targets must be in [0, 1]")
    for index, value in sample.features.items():
        if not isinstance(index, int) or isinstance(index, bool) or index < 0:
            raise ValueError("feature indices must be non-negative integers")
        as_decimal(value)
    return target, weight


def prediction_score(snapshot: ModelSnapshot, features: Mapping[int, DecimalLike]) -> Decimal:
    config = snapshot.config
    with decimal_context(config.precision):
        accumulator = ExactDecimalAccumulator(config.max_alignment_digits)
        accumulator.add(snapshot.bias)
        for index in sorted(features):
            value = as_decimal(features[index])
            if value.is_zero():
                continue
            if not isinstance(index, int) or isinstance(index, bool) or index < 0:
                raise ValueError("feature indices must be non-negative integers")
            weight = snapshot.weights.get(index, Decimal(0))
            accumulator.add(weight * value)
        return accumulator.value()


def compute_raw_gradient(snapshot: ModelSnapshot, samples: Sequence[Sample]) -> RawGradient:
    """Compute one exact aggregate of rounded per-sample contributions."""
    config = snapshot.config
    raw = RawGradient.empty(config.max_alignment_digits)
    with decimal_context(config.precision):
        zero = Decimal(0)
        for sample in samples:
            target, sample_weight = _validate_sample(sample, config.task)
            if sample_weight.is_zero():
                raw.sample_count += 1
                continue
            score = prediction_score(snapshot, sample.features)
            if config.task is Task.LOGISTIC:
                error = sigmoid(score) - target
                loss = logistic_loss(score, target)
            else:
                error = score - target
                loss = (error * error) / Decimal(2)
            weighted_error = sample_weight * error
            raw.loss_sum.add(sample_weight * loss)
            raw.bias_sum.add(weighted_error)
            raw.total_weight.add(sample_weight)
            for index in sorted(sample.features):
                value = as_decimal(sample.features[index])
                if value.is_zero():
                    continue
                feature_sum = raw.feature_sums.setdefault(
                    index, ExactDecimalAccumulator(config.max_alignment_digits)
                )
                feature_sum.add(weighted_error * value)
            raw.sample_count += 1
        if raw.total_weight.value() <= zero:
            raise ValueError("batch must contain at least one positive sample weight")
    return raw


def finalize_gradient(raw: RawGradient, config: LearnerConfig) -> BatchGradient:
    with decimal_context(config.precision):
        total_weight = raw.total_weight.value()
        if total_weight <= 0:
            raise ValueError("batch must contain at least one positive sample weight")
        features = {
            index: accumulator.value() / total_weight
            for index, accumulator in raw.feature_sums.items()
        }
        return BatchGradient(
            features=features,
            bias=raw.bias_sum.value() / total_weight,
            loss=raw.loss_sum.value() / total_weight,
            total_weight=total_weight,
            sample_count=raw.sample_count,
        )


class AdaptiveLinearLearner:
    """Online regression/logistic learner with AdaGrad and adaptive precision.

    A batch update is atomic: if any nonzero accumulator increment or parameter
    step is rounded away, the whole batch is retried at higher precision.
    """

    def __init__(self, config: LearnerConfig | None = None) -> None:
        self.config = config or LearnerConfig()
        self.weights: dict[int, Decimal] = {}
        self.accumulators: dict[int, Decimal] = {}
        self.bias = Decimal(0)
        self.bias_accumulator = Decimal(0)
        self.samples_seen = 0

    def snapshot(self) -> ModelSnapshot:
        return ModelSnapshot(
            config=self.config,
            weights=dict(self.weights),
            accumulators=dict(self.accumulators),
            bias=self.bias,
            bias_accumulator=self.bias_accumulator,
            samples_seen=self.samples_seen,
        )

    def _next_precision(self) -> int:
        return min(
            self.config.max_precision,
            max(self.config.precision + 8, self.config.precision * 3 // 2),
        )

    @staticmethod
    def _prepare_update(snapshot: ModelSnapshot, gradient: BatchGradient) -> _PreparedUpdate:
        config = snapshot.config
        weights = dict(snapshot.weights)
        accumulators = dict(snapshot.accumulators)
        lost_updates = 0
        with decimal_context(config.precision):
            zero = Decimal(0)
            learning_rate = as_decimal(config.learning_rate)
            l2 = as_decimal(config.l2)
            active_indices = set(weights) | set(accumulators) | set(gradient.features)
            for index in sorted(active_indices):
                old_weight = weights.get(index, zero)
                old_accumulator = accumulators.get(index, zero)
                feature_gradient = gradient.features.get(index, zero) + l2 * old_weight
                if feature_gradient.is_zero():
                    continue
                squared_gradient = feature_gradient * feature_gradient
                new_accumulator = old_accumulator + squared_gradient
                step = learning_rate * feature_gradient / new_accumulator.sqrt()
                new_weight = old_weight - step
                if squared_gradient != 0 and new_accumulator == old_accumulator:
                    lost_updates += 1
                if step != 0 and new_weight == old_weight:
                    lost_updates += 1
                accumulators[index] = new_accumulator
                if new_weight.is_zero():
                    weights.pop(index, None)
                else:
                    weights[index] = new_weight

            old_bias = snapshot.bias
            old_bias_accumulator = snapshot.bias_accumulator
            if not gradient.bias.is_zero():
                squared_gradient = gradient.bias * gradient.bias
                new_bias_accumulator = old_bias_accumulator + squared_gradient
                step = learning_rate * gradient.bias / new_bias_accumulator.sqrt()
                new_bias = old_bias - step
                if squared_gradient != 0 and new_bias_accumulator == old_bias_accumulator:
                    lost_updates += 1
                if step != 0 and new_bias == old_bias:
                    lost_updates += 1
            else:
                new_bias = old_bias
                new_bias_accumulator = old_bias_accumulator
        return _PreparedUpdate(
            weights=weights,
            accumulators=accumulators,
            bias=new_bias,
            bias_accumulator=new_bias_accumulator,
            lost_updates=lost_updates,
        )

    def learn_batch(
        self,
        samples: Sequence[Sample],
        gradient_computer: GradientComputer | None = None,
    ) -> TrainingReport:
        if not samples:
            raise ValueError("batch cannot be empty")
        computer = gradient_computer or compute_raw_gradient
        precision_before = self.config.precision
        escalations = 0
        while True:
            snapshot = self.snapshot()
            with decimal_context(self.config.precision):
                raw = computer(snapshot, samples)
                gradient = finalize_gradient(raw, self.config)
                prepared = self._prepare_update(snapshot, gradient)
            if prepared.lost_updates and self.config.adaptive_precision:
                next_precision = self._next_precision()
                if next_precision > self.config.precision:
                    self.config = replace(self.config, precision=next_precision)
                    escalations += 1
                    continue
            if prepared.lost_updates and self.config.strict_numerics:
                raise LostUpdateError(
                    f"{prepared.lost_updates} nonzero updates were lost at "
                    f"maximum precision {self.config.precision}; raise max_precision "
                    "or explicitly set strict_numerics=False"
                )
            self.weights = prepared.weights
            self.accumulators = prepared.accumulators
            self.bias = prepared.bias
            self.bias_accumulator = prepared.bias_accumulator
            self.samples_seen += len(samples)
            return TrainingReport(
                samples=len(samples),
                loss=gradient.loss,
                precision_before=precision_before,
                precision_after=self.config.precision,
                precision_escalations=escalations,
                lost_updates_at_limit=prepared.lost_updates,
            )

    def learn_one(
        self,
        features: Mapping[int, DecimalLike],
        target: DecimalLike,
        weight: DecimalLike = Decimal(1),
    ) -> TrainingReport:
        return self.learn_batch([Sample(features, target, weight)])

    def predict_score(self, features: Mapping[int, DecimalLike]) -> Decimal:
        return prediction_score(self.snapshot(), features)

    def predict(self, features: Mapping[int, DecimalLike]) -> Decimal:
        score = self.predict_score(features)
        if self.config.task is Task.LOGISTIC:
            with decimal_context(self.config.precision):
                return sigmoid(score)
        return score

    def predict_label(self, features: Mapping[int, DecimalLike]) -> int:
        if self.config.task is not Task.LOGISTIC:
            raise ValueError("predict_label is only available for logistic models")
        return int(self.predict(features) >= Decimal("0.5"))

    def evaluate(self, samples: Sequence[Sample]) -> Evaluation:
        if not samples:
            raise ValueError("evaluation batch cannot be empty")
        with decimal_context(self.config.precision):
            loss_sum = ExactDecimalAccumulator(self.config.max_alignment_digits)
            squared_error_sum = ExactDecimalAccumulator(self.config.max_alignment_digits)
            total_weight = ExactDecimalAccumulator(self.config.max_alignment_digits)
            correct_weight = ExactDecimalAccumulator(self.config.max_alignment_digits)
            evaluated = 0
            for sample in samples:
                target, weight = _validate_sample(sample, self.config.task)
                if weight.is_zero():
                    continue
                score = self.predict_score(sample.features)
                if self.config.task is Task.LOGISTIC:
                    probability = sigmoid(score)
                    loss = logistic_loss(score, target)
                    is_correct = (probability >= Decimal("0.5")) == (target >= Decimal("0.5"))
                    if is_correct:
                        correct_weight.add(weight)
                else:
                    probability = score
                    loss = (score - target) * (score - target) / Decimal(2)
                error = probability - target
                loss_sum.add(weight * loss)
                squared_error_sum.add(weight * error * error)
                total_weight.add(weight)
                evaluated += 1
            if evaluated == 0:
                raise ValueError("evaluation requires a positive sample weight")
            denominator = total_weight.value()
            return Evaluation(
                samples=evaluated,
                loss=loss_sum.value() / denominator,
                mean_squared_error=squared_error_sum.value() / denominator,
                accuracy=(correct_weight.value() / denominator)
                if self.config.task is Task.LOGISTIC else None,
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "format_version": FORMAT_VERSION,
            "config": self.config.to_dict(),
            "state": {
                "weights": {str(k): str(v) for k, v in sorted(self.weights.items())},
                "accumulators": {str(k): str(v) for k, v in sorted(self.accumulators.items())},
                "bias": str(self.bias),
                "bias_accumulator": str(self.bias_accumulator),
                "samples_seen": self.samples_seen,
            },
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> AdaptiveLinearLearner:
        if payload.get("format_version") != FORMAT_VERSION:
            raise ValueError("unsupported checkpoint format")
        config_data = payload.get("config")
        state = payload.get("state")
        if not isinstance(config_data, Mapping) or not isinstance(state, Mapping):
            raise ValueError("invalid checkpoint structure")
        config = LearnerConfig(**dict(config_data))
        model = cls(config)
        weights = state.get("weights")
        accumulators = state.get("accumulators")
        if not isinstance(weights, Mapping) or not isinstance(accumulators, Mapping):
            raise ValueError("invalid checkpoint state")
        model.weights = {int(k): as_decimal(v) for k, v in weights.items()}
        model.accumulators = {int(k): as_decimal(v) for k, v in accumulators.items()}
        model.bias = as_decimal(state["bias"])
        model.bias_accumulator = as_decimal(state["bias_accumulator"])
        model.samples_seen = int(state["samples_seen"])
        if model.samples_seen < 0:
            raise ValueError("samples_seen cannot be negative")
        return model

    def save(self, path: str | Path) -> str:
        """Atomically write a JSON checkpoint and a SHA-256 sidecar."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        encoded = (json.dumps(self.to_dict(), sort_keys=True, indent=2) + "\n").encode("utf-8")
        digest = hashlib.sha256(encoded).hexdigest()
        temporary_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=destination.parent, prefix=destination.name + ".", delete=False
            ) as temporary:
                temporary_name = temporary.name
                temporary.write(encoded)
                temporary.flush()
                os.fsync(temporary.fileno())
            os.replace(temporary_name, destination)
            destination.with_suffix(destination.suffix + ".sha256").write_text(
                f"{digest}  {destination.name}\n", encoding="ascii"
            )
        finally:
            if temporary_name and os.path.exists(temporary_name):
                os.unlink(temporary_name)
        return digest

    @classmethod
    def load(cls, path: str | Path, verify_checksum: bool = True) -> AdaptiveLinearLearner:
        source = Path(path)
        encoded = source.read_bytes()
        sidecar = source.with_suffix(source.suffix + ".sha256")
        if verify_checksum and sidecar.exists():
            expected = sidecar.read_text(encoding="ascii").split()[0]
            actual = hashlib.sha256(encoded).hexdigest()
            if expected != actual:
                raise ValueError("checkpoint checksum mismatch")
        return cls.from_dict(json.loads(encoded.decode("utf-8")))
