"""
Tests for array_ops module.

Run with: python -m unittest tests.test_array_ops -v
"""

import unittest
import numpy as np
from numpy.testing import assert_array_equal, assert_allclose

from src.array_ops import (
    find_first_occurrence,
    find_all_occurrences,
    filter_by_threshold,
    generate_random_indices,
    safe_divide_where,
    get_elements_at_positions,
)


class TestFindFirstOccurrence(unittest.TestCase):
    """Tests for find_first_occurrence function."""

    def test_value_exists(self):
        """Should return index of first occurrence."""
        arr = np.array([1, 2, 3, 2, 5])
        result = find_first_occurrence(arr, 2)
        self.assertEqual(result, 1)

    def test_value_at_start(self):
        """Should return 0 when value is at start."""
        arr = np.array([5, 1, 2, 3])
        result = find_first_occurrence(arr, 5)
        self.assertEqual(result, 0)

    def test_value_not_found(self):
        """Should return None when value not in array."""
        arr = np.array([1, 2, 3])
        result = find_first_occurrence(arr, 99)
        self.assertIsNone(result)

    def test_empty_array(self):
        """Should return None for empty array."""
        arr = np.array([])
        result = find_first_occurrence(arr, 1)
        self.assertIsNone(result)


class TestFindAllOccurrences(unittest.TestCase):
    """Tests for find_all_occurrences function."""

    def test_multiple_occurrences(self):
        """Should return all indices where value occurs."""
        arr = np.array([1, 2, 1, 3, 1])
        result = find_all_occurrences(arr, 1)
        assert_array_equal(result, np.array([0, 2, 4]))

    def test_single_occurrence(self):
        """Should return single-element array for one occurrence."""
        arr = np.array([1, 2, 3, 4])
        result = find_all_occurrences(arr, 3)
        assert_array_equal(result, np.array([2]))

    def test_no_occurrences(self):
        """Should return empty array when value not found."""
        arr = np.array([1, 2, 3])
        result = find_all_occurrences(arr, 99)
        self.assertEqual(len(result), 0)


class TestFilterByThreshold(unittest.TestCase):
    """Tests for filter_by_threshold function."""

    def test_reproducible_with_same_rng(self):
        """Same RandomState should give same results."""
        arr = np.array([1.0, 5.0, 3.0, 7.0, 2.0, 8.0, 4.0, 9.0])
        threshold = 3.0

        rng1 = np.random.RandomState(42)
        result1 = filter_by_threshold(arr, threshold, rng1)

        rng2 = np.random.RandomState(42)
        result2 = filter_by_threshold(arr, threshold, rng2)

        assert_array_equal(result1, result2)

    def test_all_below_threshold(self):
        """Should return empty array when all values below threshold."""
        arr = np.array([1.0, 2.0, 3.0])
        rng = np.random.RandomState(42)
        result = filter_by_threshold(arr, 10.0, rng)
        self.assertEqual(len(result), 0)

    def test_values_above_threshold(self):
        """Selected values should all be above threshold."""
        arr = np.array([1.0, 5.0, 3.0, 7.0, 2.0, 8.0])
        threshold = 4.0
        rng = np.random.RandomState(42)
        result = filter_by_threshold(arr, threshold, rng)
        self.assertTrue(np.all(result > threshold))


class TestGenerateRandomIndices(unittest.TestCase):
    """Tests for generate_random_indices function."""

    def test_indices_in_valid_range(self):
        """All indices should be in range [0, n-1]."""
        n = 10
        k = 5
        result = generate_random_indices(n, k, seed=42)
        self.assertTrue(np.all(result >= 0))
        self.assertTrue(np.all(result < n))  # Must be strictly less than n

    def test_reproducible_with_same_seed(self):
        """Same seed should give same results."""
        result1 = generate_random_indices(100, 10, seed=123)
        result2 = generate_random_indices(100, 10, seed=123)
        assert_array_equal(result1, result2)

    def test_indices_unique(self):
        """All returned indices should be unique."""
        result = generate_random_indices(100, 20, seed=42)
        self.assertEqual(len(result), len(np.unique(result)))


class TestSafeDivideWhere(unittest.TestCase):
    """Tests for safe_divide_where function."""

    def test_normal_division(self):
        """Should perform normal division where denominator is non-zero."""
        num = np.array([10.0, 20.0, 30.0])
        denom = np.array([2.0, 4.0, 5.0])
        result = safe_divide_where(num, denom)
        assert_allclose(result, np.array([5.0, 5.0, 6.0]))

    def test_zero_denominator_uses_default(self):
        """Should return default where denominator is zero."""
        num = np.array([10.0, 20.0, 30.0])
        denom = np.array([2.0, 0.0, 5.0])
        result = safe_divide_where(num, denom, default=-1.0)
        assert_allclose(result, np.array([5.0, -1.0, 6.0]))

    def test_no_warnings_with_zero_denom(self):
        """Should not raise warnings even with zero denominators."""
        import warnings
        num = np.array([1.0, 2.0])
        denom = np.array([0.0, 0.0])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            # This should not raise any warnings
            result = safe_divide_where(num, denom, default=0.0)
        assert_allclose(result, np.array([0.0, 0.0]))


class TestGetElementsAtPositions(unittest.TestCase):
    """Tests for get_elements_at_positions function."""

    def test_integer_array(self):
        """Should correctly retrieve integer elements."""
        arr = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        positions = [(0, 0), (1, 1), (2, 2)]
        result = get_elements_at_positions(arr, positions)
        assert_array_equal(result, np.array([1, 5, 9]))

    def test_float_array(self):
        """Should preserve float values (not truncate to int)."""
        arr = np.array([[1.5, 2.5], [3.5, 4.5]])
        positions = [(0, 1), (1, 0)]
        result = get_elements_at_positions(arr, positions)
        assert_allclose(result, np.array([2.5, 3.5]))

    def test_empty_positions(self):
        """Should return empty array for empty positions list."""
        arr = np.array([[1, 2], [3, 4]])
        positions = []
        result = get_elements_at_positions(arr, positions)
        self.assertEqual(len(result), 0)


if __name__ == '__main__':
    unittest.main()
