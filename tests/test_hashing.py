from decimal import Decimal
import unittest

from precisionscale import StableFeatureHasher


class HashingTests(unittest.TestCase):
    def test_hash_is_stable(self) -> None:
        hasher = StableFeatureHasher(n_features=1009)
        first = hasher.index_and_sign("customer:age")
        second = hasher.index_and_sign("customer:age")
        self.assertEqual(first, second)
        self.assertGreaterEqual(first[0], 0)
        self.assertLess(first[0], 1009)
        self.assertIn(first[1], (-1, 1))

    def test_collisions_are_accumulated_exactly(self) -> None:
        hasher = StableFeatureHasher(n_features=1, signed=False, precision=60)
        transformed = hasher.transform({"a": "1.25", "b": "2.75", "c": 0})
        self.assertEqual(transformed, {0: Decimal(4)})

    def test_signed_hashing_changes_at_least_one_sign(self) -> None:
        hasher = StableFeatureHasher(n_features=1000, signed=True)
        signs = {hasher.index_and_sign(f"feature-{index}")[1] for index in range(30)}
        self.assertEqual(signs, {-1, 1})

    def test_invalid_sizes(self) -> None:
        with self.assertRaises(ValueError):
            StableFeatureHasher(n_features=0)


if __name__ == "__main__":
    unittest.main()
