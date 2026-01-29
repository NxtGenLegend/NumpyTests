"""
Array Operations Module

This module contains functions for common array operations.
There are bugs in this code - fix them to make the tests pass!
"""

import numpy as np


def find_first_occurrence(arr, value):
    """
    Find the index of the first occurrence of value in arr.

    Parameters
    ----------
    arr : np.ndarray
        1D array to search in
    value : scalar
        Value to search for

    Returns
    -------
    int or None
        Index of first occurrence, or None if not found
    """
    # BUG: np.nonzero returns a tuple, need to unpack with [0]
    indices = np.nonzero(arr == value)
    if len(indices) == 0:
        return None
    return indices[0]


def find_all_occurrences(arr, value):
    """
    Find all indices where arr equals value.

    Parameters
    ----------
    arr : np.ndarray
        1D array to search in
    value : scalar
        Value to search for

    Returns
    -------
    np.ndarray
        Array of indices where value occurs
    """
    # BUG: np.where with single argument returns tuple, need [0]
    return np.where(arr == value)


def filter_by_threshold(arr, threshold, rng):
    """
    Randomly select elements above threshold.
    Returns half of the qualifying elements, randomly chosen.

    Parameters
    ----------
    arr : np.ndarray
        Array to filter
    threshold : float
        Minimum value threshold
    rng : np.random.RandomState
        Random state for reproducibility

    Returns
    -------
    np.ndarray
        Randomly selected elements above threshold
    """
    above_threshold = arr[arr > threshold]
    if len(above_threshold) == 0:
        return np.array([])

    n_select = max(1, len(above_threshold) // 2)

    # BUG: Using np.random instead of the passed rng parameter
    indices = np.random.choice(len(above_threshold), size=n_select, replace=False)
    return above_threshold[indices]


def generate_random_indices(n, k, seed):
    """
    Generate k unique random indices from 0 to n-1 (inclusive).

    Parameters
    ----------
    n : int
        Upper bound (exclusive for range, so indices are 0 to n-1)
    k : int
        Number of indices to generate
    seed : int
        Random seed for reproducibility

    Returns
    -------
    np.ndarray
        Array of k unique random indices
    """
    # BUG: Creating new RandomState inside function means
    # calling this function twice with same seed gives same result,
    # but the bug is actually: randint upper bound is EXCLUSIVE
    # so randint(0, n) gives 0 to n-1, which is actually correct here.
    # The REAL bug: using n as upper bound but n should give 0 to n-1
    # Actually let me make a different bug - using n+1 as upper bound
    # which could give index n (out of bounds for array of size n)
    rng = np.random.RandomState(seed)
    # BUG: randint(0, n+1) can return n, but valid indices are 0 to n-1
    indices = rng.randint(0, n + 1, size=k)
    return np.unique(indices)


def safe_divide_where(numerator, denominator, default=0.0):
    """
    Safely divide arrays, returning default where denominator is zero.

    Parameters
    ----------
    numerator : np.ndarray
        Numerator array
    denominator : np.ndarray
        Denominator array
    default : float
        Value to use where denominator is zero

    Returns
    -------
    np.ndarray
        Result of division with default for zero denominators
    """
    # BUG: Both branches of np.where evaluate before selection,
    # causing division by zero warning/error
    return np.where(denominator != 0, numerator / denominator, default)


def get_elements_at_positions(arr, positions):
    """
    Get elements from arr at the given positions (2D case).

    Parameters
    ----------
    arr : np.ndarray
        2D array to index into
    positions : list of tuples
        List of (row, col) positions

    Returns
    -------
    np.ndarray
        1D array of elements at the specified positions
    """
    if len(positions) == 0:
        return np.array([])

    rows = np.array([p[0] for p in positions])
    cols = np.array([p[1] for p in positions])

    # BUG: This is actually correct, but let's add a subtle bug
    # by returning in wrong dtype when array is float
    result = arr[rows, cols]
    # BUG: Forcing int dtype when result might need to be float
    return result.astype(int)
