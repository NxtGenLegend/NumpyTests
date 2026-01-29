"""
Tests for statistics module.

Run with: python -m unittest tests.test_statistics -v
"""

import unittest
import numpy as np
from numpy.testing import assert_array_equal, assert_allclose

from src.statistics import (
    normalize_rows,
    count_occurrences,
    compute_column_stats,
    safe_max,
    weighted_average,
    compare_arrays_equal,
    sum_large_integers,
    get_nonzero_positions_2d,
    filter_positive_and_compute_mean,
)


class TestNormalizeRows(unittest.TestCase):
    """Tests for normalize_rows function."""

    def test_basic_normalization(self):
        """Each row should sum to 1 after normalization."""
        matrix = np.array([[1.0, 2.0, 3.0], [4.0, 4.0, 4.0]])
        result = normalize_rows(matrix)
        row_sums = np.sum(result, axis=1)
        assert_allclose(row_sums, np.array([1.0, 1.0]))

    def test_preserves_shape(self):
        """Output should have same shape as input."""
        matrix = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        result = normalize_rows(matrix)
        self.assertEqual(result.shape, matrix.shape)

    def test_values_correct(self):
        """Normalized values should be correct."""
        matrix = np.array([[2.0, 2.0], [1.0, 3.0]])
        result = normalize_rows(matrix)
        expected = np.array([[0.5, 0.5], [0.25, 0.75]])
        assert_allclose(result, expected)


class TestCountOccurrences(unittest.TestCase):
    """Tests for count_occurrences function."""

    def test_basic_counting(self):
        """Should count occurrences correctly."""
        arr = np.array([0, 1, 1, 2, 2, 2])
        result = count_occurrences(arr, n_categories=3)
        assert_array_equal(result, np.array([1, 2, 3]))

    def test_output_length_matches_n_categories(self):
        """Output length should equal n_categories even if some not present."""
        arr = np.array([0, 0, 2])  # Category 1 not present, categories 3,4 not present
        result = count_occurrences(arr, n_categories=5)
        self.assertEqual(len(result), 5)
        assert_array_equal(result, np.array([2, 0, 1, 0, 0]))

    def test_empty_array(self):
        """Should return zeros for empty array."""
        arr = np.array([], dtype=int)
        result = count_occurrences(arr, n_categories=3)
        assert_array_equal(result, np.array([0, 0, 0]))


class TestComputeColumnStats(unittest.TestCase):
    """Tests for compute_column_stats function."""

    def test_column_stats_correct(self):
        """Should compute stats for each column (not row)."""
        matrix = np.array([
            [1, 4, 7],
            [2, 5, 8],
            [3, 6, 9]
        ])
        mins, maxs, means = compute_column_stats(matrix)

        # Column 0: [1,2,3] -> min=1, max=3, mean=2
        # Column 1: [4,5,6] -> min=4, max=6, mean=5
        # Column 2: [7,8,9] -> min=7, max=9, mean=8
        assert_array_equal(mins, np.array([1, 4, 7]))
        assert_array_equal(maxs, np.array([3, 6, 9]))
        assert_allclose(means, np.array([2.0, 5.0, 8.0]))

    def test_output_length_equals_num_columns(self):
        """Each output array should have length equal to number of columns."""
        matrix = np.array([[1, 2, 3, 4], [5, 6, 7, 8]])
        mins, maxs, means = compute_column_stats(matrix)
        self.assertEqual(len(mins), 4)
        self.assertEqual(len(maxs), 4)
        self.assertEqual(len(means), 4)


class TestSafeMax(unittest.TestCase):
    """Tests for safe_max function."""

    def test_normal_array(self):
        """Should return max of non-empty array."""
        arr = np.array([1, 5, 3, 2])
        result = safe_max(arr)
        self.assertEqual(result, 5)

    def test_empty_array_returns_default(self):
        """Should return default for empty array."""
        arr = np.array([])
        result = safe_max(arr, default=-999)
        self.assertEqual(result, -999)

    def test_empty_array_default_none(self):
        """Should return None as default for empty array."""
        arr = np.array([])
        result = safe_max(arr, default=None)
        self.assertIsNone(result)

    def test_single_element(self):
        """Should work with single element array."""
        arr = np.array([42])
        result = safe_max(arr)
        self.assertEqual(result, 42)


class TestWeightedAverage(unittest.TestCase):
    """Tests for weighted_average function."""

    def test_equal_weights(self):
        """Equal weights should give regular mean."""
        values = np.array([10.0, 20.0, 30.0])
        weights = np.array([1.0, 1.0, 1.0])
        result = weighted_average(values, weights)
        self.assertAlmostEqual(result, 20.0)

    def test_unequal_weights(self):
        """Should correctly weight values."""
        values = np.array([10.0, 20.0])
        weights = np.array([0.25, 0.75])
        result = weighted_average(values, weights)
        # Expected: 10*0.25 + 20*0.75 = 2.5 + 15 = 17.5
        self.assertAlmostEqual(result, 17.5)

    def test_float_weights_preserved(self):
        """Should handle fractional weights correctly."""
        values = np.array([100.0, 200.0])
        weights = np.array([0.3, 0.7])
        result = weighted_average(values, weights)
        # Expected: 100*0.3 + 200*0.7 = 30 + 140 = 170
        self.assertAlmostEqual(result, 170.0)


class TestCompareArraysEqual(unittest.TestCase):
    """Tests for compare_arrays_equal function."""

    def test_identical_arrays(self):
        """Identical arrays should be equal."""
        arr1 = np.array([1.0, 2.0, 3.0])
        arr2 = np.array([1.0, 2.0, 3.0])
        self.assertTrue(compare_arrays_equal(arr1, arr2))

    def test_floating_point_near_equal(self):
        """Arrays differing by floating point error should be equal."""
        arr1 = np.array([0.1 + 0.2])
        arr2 = np.array([0.3])
        # These are not exactly equal due to floating point, but should be
        # considered equal for practical purposes
        self.assertTrue(compare_arrays_equal(arr1, arr2))

    def test_different_arrays(self):
        """Different arrays should not be equal."""
        arr1 = np.array([1.0, 2.0, 3.0])
        arr2 = np.array([1.0, 2.0, 4.0])
        self.assertFalse(compare_arrays_equal(arr1, arr2))


class TestSumLargeIntegers(unittest.TestCase):
    """Tests for sum_large_integers function."""

    def test_small_integers(self):
        """Should correctly sum small integers."""
        arr = np.array([1, 2, 3, 4, 5])
        result = sum_large_integers(arr)
        self.assertEqual(result, 15)

    def test_large_integers_no_overflow(self):
        """Should handle large integers without overflow."""
        # Values that would overflow int32 but not int64
        arr = np.array([2_000_000_000, 2_000_000_000, 2_000_000_000])
        result = sum_large_integers(arr)
        expected = 6_000_000_000
        self.assertEqual(result, expected)


class TestGetNonzeroPositions2D(unittest.TestCase):
    """Tests for get_nonzero_positions_2d function."""

    def test_basic_case(self):
        """Should return correct (row, col) positions."""
        matrix = np.array([
            [0, 1, 0],
            [2, 0, 3],
            [0, 0, 0]
        ])
        result = get_nonzero_positions_2d(matrix)
        expected = [(0, 1), (1, 0), (1, 2)]
        self.assertEqual(result, expected)

    def test_all_zeros(self):
        """Should return empty list for all-zero matrix."""
        matrix = np.zeros((3, 3))
        result = get_nonzero_positions_2d(matrix)
        self.assertEqual(result, [])

    def test_all_nonzero(self):
        """Should return all positions for fully non-zero matrix."""
        matrix = np.array([[1, 2], [3, 4]])
        result = get_nonzero_positions_2d(matrix)
        expected = [(0, 0), (0, 1), (1, 0), (1, 1)]
        self.assertEqual(result, expected)


class TestFilterPositiveAndComputeMean(unittest.TestCase):
    """Tests for filter_positive_and_compute_mean function."""

    def test_mixed_values(self):
        """Should only include positive values in mean."""
        arr = np.array([-5, -2, 0, 3, 7, 10])
        result = filter_positive_and_compute_mean(arr)
        # Positive values: 3, 7, 10 -> mean = 20/3 = 6.666...
        self.assertAlmostEqual(result, 20/3)

    def test_all_negative(self):
        """Should return None if no positive values."""
        arr = np.array([-5, -2, -1, 0])
        result = filter_positive_and_compute_mean(arr)
        self.assertIsNone(result)

    def test_all_positive(self):
        """Should include all values if all positive."""
        arr = np.array([2, 4, 6])
        result = filter_positive_and_compute_mean(arr)
        self.assertAlmostEqual(result, 4.0)


if __name__ == '__main__':
    unittest.main()
