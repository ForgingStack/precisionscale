from decimal import Decimal
import random
import unittest

from precisionscale.numerics import (
    ExactDecimalAccumulator,
    NumericalRangeError,
    as_decimal,
    decimal_context,
    exact_sum,
    logistic_loss,
    sigmoid,
)


class ExactAccumulatorTests(unittest.TestCase):
    def test_preserves_digits_beyond_float64(self) -> None:
        with decimal_context(80):
            result = exact_sum([Decimal(1), Decimal("1e-60"), Decimal(-1)])
        self.assertEqual(result, Decimal("1e-60"))
        naive_float_sum = 0.0
        for value in [1.0, 1e-60, -1.0]:
            naive_float_sum += value
        self.assertEqual(naive_float_sum, 0.0)

    def test_order_independence(self) -> None:
        values = [Decimal("1e-40"), Decimal("3.141592653589793238462643383279"),
                  Decimal("-2.5"), Decimal("7e20")] * 10
        with decimal_context(80):
            expected = exact_sum(values)
            for seed in range(10):
                random.Random(seed).shuffle(values)
                self.assertEqual(exact_sum(values), expected)

    def test_merge_matches_single_accumulator(self) -> None:
        left = ExactDecimalAccumulator()
        right = ExactDecimalAccumulator()
        combined = ExactDecimalAccumulator()
        for index, text in enumerate(["1.25", "1e-30", "-9e10", "0.00000000000000000004"]):
            (left if index % 2 else right).add(Decimal(text))
            combined.add(text)
        left.merge(right)
        with decimal_context(70):
            self.assertEqual(left.value(), combined.value())

    def test_zero_does_not_force_extreme_alignment(self) -> None:
        accumulator = ExactDecimalAccumulator(max_alignment_digits=10)
        accumulator.add("1")
        accumulator.add(Decimal("0e-999999"))
        self.assertEqual(accumulator.value(), Decimal(1))

    def test_alignment_guard_fails_loudly(self) -> None:
        accumulator = ExactDecimalAccumulator(max_alignment_digits=10)
        accumulator.add("1e100")
        with self.assertRaises(NumericalRangeError):
            accumulator.add("1e-100")

    def test_nonfinite_values_rejected(self) -> None:
        for value in [Decimal("NaN"), Decimal("Infinity"), float("inf")]:
            with self.assertRaises(ValueError):
                as_decimal(value)


class StableFunctionTests(unittest.TestCase):
    def test_sigmoid_extremes(self) -> None:
        with decimal_context(60):
            self.assertEqual(sigmoid(Decimal(0)), Decimal("0.5"))
            self.assertLess(abs(sigmoid(Decimal(10000)) - 1), Decimal("1e-50"))
            self.assertLess(sigmoid(Decimal(-10000)), Decimal("1e-50"))

    def test_logistic_loss_is_finite_at_extremes(self) -> None:
        with decimal_context(60):
            positive = logistic_loss(Decimal(10000), Decimal(1))
            negative = logistic_loss(Decimal(-10000), Decimal(0))
        self.assertLess(positive, Decimal("1e-50"))
        self.assertLess(negative, Decimal("1e-50"))


if __name__ == "__main__":
    unittest.main()
