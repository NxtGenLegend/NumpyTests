"""
Statistics Module

This module contains functions for statistical operations on arrays.
There are bugs in this code - fix them to make the tests pass!
"""

import numpy as np


def normalize_rows(matrix):
    """
    Normalize each row of a matrix to sum to 1.

    Parameters
    ----------
    matrix : np.ndarray
        2D array where each row should be normalized

    Returns
    -------
    np.ndarray
        Matrix with each row summing to 1
    """
    # BUG: Missing keepdims=True causes shape mismatch during broadcast
    row_sums = np.sum(matrix, axis=1)
    return matrix / row_sums


def count_occurrences(arr, n_categories):
    """
    Count occurrences of each category (0 to n_categories-1).

    Parameters
    ----------
    arr : np.ndarray
        Array of non-negative integer category labels
    n_categories : int
        Total number of categories (ensures output length)

    Returns
    -------
    np.ndarray
        Array of length n_categories with counts
    """
    # BUG: Missing minlength parameter - if max(arr) < n_categories-1,
    # output will be too short
    return np.bincount(arr)


def compute_column_stats(matrix):
    """
    Compute min, max, and mean for each column.

    Parameters
    ----------
    matrix : np.ndarray
        2D array

    Returns
    -------
    tuple of (np.ndarray, np.ndarray, np.ndarray)
        (column_mins, column_maxs, column_means)
    """
    # BUG: Wrong axis - axis=1 operates across rows, not down columns
    # To get column stats, need axis=0
    col_mins = np.min(matrix, axis=1)
    col_maxs = np.max(matrix, axis=1)
    col_means = np.mean(matrix, axis=1)
    return col_mins, col_maxs, col_means


def safe_max(arr, default=None):
    """
    Return max of array, or default if array is empty.

    Parameters
    ----------
    arr : np.ndarray
        Array to find max of
    default : any
        Value to return if array is empty

    Returns
    -------
    scalar
        Maximum value or default
    """
    # BUG: Not handling empty array - np.max raises ValueError on empty
    return np.max(arr)


def weighted_average(values, weights):
    """
    Compute weighted average of values.

    Parameters
    ----------
    values : np.ndarray
        Values to average
    weights : np.ndarray
        Weights for each value (should sum to 1, or will be normalized)

    Returns
    -------
    float
        Weighted average
    """
    # BUG: Integer dtype causes precision loss
    weights = weights.astype(int)  # This truncates float weights!
    normalized_weights = weights / np.sum(weights)
    return np.sum(values * normalized_weights)


def compare_arrays_equal(arr1, arr2):
    """
    Check if two float arrays are approximately equal.

    Parameters
    ----------
    arr1 : np.ndarray
        First array
    arr2 : np.ndarray
        Second array

    Returns
    -------
    bool
        True if arrays are approximately equal
    """
    # BUG: Using == for float comparison instead of np.allclose
    return np.all(arr1 == arr2)


def sum_large_integers(arr):
    """
    Sum an array of large integers safely.

    Parameters
    ----------
    arr : np.ndarray
        Array of integers (potentially large values)

    Returns
    -------
    int
        Sum of all values
    """
    # BUG: No dtype specification can cause overflow on int64
    # For very large values, need to use dtype=np.int64 or dtype=object
    # Actually the bug here is that we're not handling potential overflow
    # Let's make the bug: we're using int32 when we need int64
    return np.sum(arr.astype(np.int32))


def get_nonzero_positions_2d(matrix):
    """
    Get (row, col) positions of all non-zero elements.

    Parameters
    ----------
    matrix : np.ndarray
        2D array

    Returns
    -------
    list of tuples
        List of (row, col) positions
    """
    # BUG: Not unpacking the two return arrays correctly
    # np.nonzero on 2D returns (row_indices, col_indices)
    positions = np.nonzero(matrix)
    # This creates wrong result - positions is a tuple of two arrays
    # but we're treating it as if it's already paired
    result = []
    for i in range(len(positions)):
        result.append((positions[0], positions[1]))  # Wrong indexing
    return result


def filter_positive_and_compute_mean(arr):
    """
    Filter to positive values only and compute their mean.

    Parameters
    ----------
    arr : np.ndarray
        Array that may contain positive, zero, and negative values

    Returns
    -------
    float or None
        Mean of positive values, or None if no positive values
    """
    # BUG: Using 'and' instead of '&' for element-wise boolean operation
    # Also forgetting that comparison should be > 0, not checking two conditions
    positive_mask = (arr > 0) and (arr < 1000)  # Should use & for element-wise
    positive_values = arr[positive_mask]

    if len(positive_values) == 0:
        return None
    return np.mean(positive_values)
