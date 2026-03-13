"""Efficient aggregation using itertools, heapq, and streaming algorithms."""

import heapq
import itertools
import math


def group_aggregate(iterable, key_fn, agg_fn):
    """Group sorted data by key and aggregate each group.

    Uses itertools.groupby — input must be sorted by the same key.

    Args:
        iterable: Pre-sorted iterable of records.
        key_fn: Function to extract the grouping key from a record.
        agg_fn: Function that takes (key, group_iterator) and returns a result.

    Yields:
        Aggregated result per group.
    """
    for key, group in itertools.groupby(iterable, key=key_fn):
        yield agg_fn(key, group)


class StreamingStats:
    """Compute running mean and standard deviation without storing all values.

    Uses Welford's online algorithm for numerical stability.
    """

    def __init__(self):
        self.n = 0
        self._mean = 0.0
        self._m2 = 0.0

    def update(self, value):
        """Add a new value to the running statistics."""
        self.n += 1
        delta = value - self._mean
        self._mean += delta / self.n
        delta2 = value - self._mean
        self._m2 += delta * delta2

    @property
    def mean(self):
        return self._mean if self.n > 0 else 0.0

    @property
    def variance(self):
        return self._m2 / self.n if self.n > 1 else 0.0

    @property
    def std(self):
        return math.sqrt(self.variance)


def streaming_stats(iterable, value_fn=None):
    """Compute mean and std over an iterable in a single pass.

    Args:
        iterable: Items to process.
        value_fn: Optional function to extract a numeric value from each item.
                  If None, items are used directly.

    Returns:
        StreamingStats instance with mean, std, variance, and n.
    """
    stats = StreamingStats()
    for item in iterable:
        val = value_fn(item) if value_fn else item
        stats.update(val)
    return stats


def top_n(iterable, n, key=None):
    """Return the top N items using heapq (O(k log n) instead of full sort).

    Args:
        iterable: Items to select from.
        n: Number of top items to return.
        key: Optional key function for comparison.

    Returns:
        List of top N items in descending order.
    """
    return heapq.nlargest(n, iterable, key=key)
