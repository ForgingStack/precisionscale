"""Deterministic, configurable-precision numerical primitives."""

from __future__ import annotations

from contextlib import contextmanager
from decimal import (
    Decimal,
    DivisionByZero,
    InvalidOperation,
    Overflow,
    ROUND_HALF_EVEN,
    localcontext,
)
from typing import Iterable, Iterator, TypeAlias

DecimalLike: TypeAlias = Decimal | str | int | float


class NumericalRangeError(ArithmeticError):
    """Raised when exact accumulation would require excessive alignment."""


def as_decimal(value: DecimalLike) -> Decimal:
    """Convert input without importing binary floating-point noise."""
    if isinstance(value, Decimal):
        result = value
    elif isinstance(value, float):
        result = Decimal(str(value))
    else:
        result = Decimal(value)
    if not result.is_finite():
        raise ValueError("only finite numeric values are supported")
    return result


@contextmanager
def decimal_context(precision: int) -> Iterator[None]:
    """Use an explicit, reproducible decimal context."""
    if precision < 2:
        raise ValueError("precision must be at least 2 decimal digits")
    with localcontext() as context:
        context.prec = precision
        context.rounding = ROUND_HALF_EVEN
        context.Emax = 999_999_999_999_999_999
        context.Emin = -999_999_999_999_999_999
        context.traps[InvalidOperation] = True
        context.traps[DivisionByZero] = True
        context.traps[Overflow] = True
        yield


def _coefficient_and_exponent(value: Decimal) -> tuple[int, int]:
    sign, digits, exponent = value.as_tuple()
    if not isinstance(exponent, int):  # pragma: no cover - finite values checked first
        raise ValueError("non-finite values cannot be accumulated")
    coefficient = 0
    for digit in digits:
        coefficient = coefficient * 10 + digit
    return (-coefficient if sign else coefficient), exponent


class ExactDecimalAccumulator:
    """Exactly add finite Decimals, independent of addition order.

    Values are aligned as integers at a common decimal exponent. Rounding occurs
    only when ``value()`` is requested. The alignment guard prevents adversarial
    exponents from forcing unbounded integer allocations.
    """

    __slots__ = ("_coefficient", "_exponent", "max_alignment_digits")

    def __init__(self, max_alignment_digits: int = 100_000) -> None:
        if max_alignment_digits < 1:
            raise ValueError("max_alignment_digits must be positive")
        self._coefficient = 0
        self._exponent = 0
        self.max_alignment_digits = max_alignment_digits

    @staticmethod
    def _check_alignment(left: int, right: int, limit: int) -> None:
        if max(left, right) > limit:
            raise NumericalRangeError(
                "exact decimal alignment exceeded the configured guard; "
                "rescale inputs or raise max_alignment_digits"
            )

    def add(self, value: DecimalLike) -> None:
        decimal_value = as_decimal(value)
        if decimal_value.is_zero():
            return
        coefficient, exponent = _coefficient_and_exponent(decimal_value)
        if self._coefficient == 0:
            self._coefficient = coefficient
            self._exponent = exponent
            return
        common_exponent = min(self._exponent, exponent)
        left_shift = self._exponent - common_exponent
        right_shift = exponent - common_exponent
        self._check_alignment(left_shift, right_shift, self.max_alignment_digits)
        self._coefficient = (
            self._coefficient * 10**left_shift + coefficient * 10**right_shift
        )
        self._exponent = common_exponent

    def merge(self, other: ExactDecimalAccumulator) -> None:
        if self.max_alignment_digits != other.max_alignment_digits:
            raise ValueError("cannot merge accumulators with different alignment guards")
        if other._coefficient == 0:
            return
        if self._coefficient == 0:
            self._coefficient = other._coefficient
            self._exponent = other._exponent
            return
        common_exponent = min(self._exponent, other._exponent)
        left_shift = self._exponent - common_exponent
        right_shift = other._exponent - common_exponent
        self._check_alignment(left_shift, right_shift, self.max_alignment_digits)
        self._coefficient = (
            self._coefficient * 10**left_shift
            + other._coefficient * 10**right_shift
        )
        self._exponent = common_exponent

    def value(self) -> Decimal:
        if self._coefficient == 0:
            return Decimal(0)
        return Decimal(self._coefficient).scaleb(self._exponent)


def exact_sum(values: Iterable[DecimalLike], max_alignment_digits: int = 100_000) -> Decimal:
    accumulator = ExactDecimalAccumulator(max_alignment_digits)
    for value in values:
        accumulator.add(value)
    return accumulator.value()


def sigmoid(score: Decimal) -> Decimal:
    """Numerically stable logistic sigmoid."""
    if score >= 0:
        return Decimal(1) / (Decimal(1) + (-score).exp())
    exponential = score.exp()
    return exponential / (Decimal(1) + exponential)


def logistic_loss(score: Decimal, target: Decimal) -> Decimal:
    """Stable binary cross-entropy for targets in [0, 1]."""
    one = Decimal(1)
    if score >= 0:
        return (one - target) * score + (one + (-score).exp()).ln()
    return -target * score + (one + score.exp()).ln()
