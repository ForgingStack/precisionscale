"""PrecisionScale: deterministic, arbitrary-precision online learning."""

from .hashing import StableFeatureHasher
from .model import (
    AdaptiveLinearLearner,
    Evaluation,
    LearnerConfig,
    LostUpdateError,
    Sample,
    Task,
    TrainingReport,
)
from .numerics import ExactDecimalAccumulator, NumericalRangeError
from .parallel import DataParallelTrainer

__all__ = [
    "AdaptiveLinearLearner",
    "DataParallelTrainer",
    "Evaluation",
    "ExactDecimalAccumulator",
    "LearnerConfig",
    "LostUpdateError",
    "NumericalRangeError",
    "Sample",
    "StableFeatureHasher",
    "Task",
    "TrainingReport",
]

__version__ = "1.0.0"
