"""Stable sparse feature hashing independent of Python's randomized hash()."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from decimal import Decimal
from typing import Mapping

from .numerics import DecimalLike, ExactDecimalAccumulator, as_decimal, decimal_context


@dataclass(frozen=True, slots=True)
class StableFeatureHasher:
    n_features: int = 2**20
    signed: bool = True
    precision: int = 50

    def __post_init__(self) -> None:
        if self.n_features < 1:
            raise ValueError("n_features must be positive")
        if self.precision < 2:
            raise ValueError("precision must be at least 2")

    def index_and_sign(self, name: str) -> tuple[int, int]:
        digest = hashlib.blake2b(
            name.encode("utf-8"), digest_size=16, person=b"precisionscale"
        ).digest()
        index = int.from_bytes(digest[:8], "big") % self.n_features
        sign = -1 if self.signed and digest[8] & 1 else 1
        return index, sign

    def transform(self, features: Mapping[str, DecimalLike]) -> dict[int, Decimal]:
        accumulators: dict[int, ExactDecimalAccumulator] = {}
        for name, value in features.items():
            index, sign = self.index_and_sign(name)
            accumulator = accumulators.setdefault(index, ExactDecimalAccumulator())
            accumulator.add(as_decimal(value) * sign)
        with decimal_context(self.precision):
            return {index: accumulator.value() for index, accumulator in accumulators.items()}
