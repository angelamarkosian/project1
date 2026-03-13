"""Data transformation pipeline using generators and caching."""

import functools


def pipeline(data, *transforms):
    """Chain multiple transform functions lazily via generators.

    Each transform receives an iterable and yields transformed items.
    No intermediate lists are materialized.

    Args:
        data: Input iterable.
        *transforms: Functions that accept an iterable and yield items.

    Returns:
        Generator yielding final transformed items.
    """
    result = data
    for transform in transforms:
        result = transform(result)
    return result


def normalize(fields, lookup_fn=None):
    """Return a transform that normalizes specified fields in each record.

    Uses lru_cache on lookup_fn to avoid recomputing repeated values.

    Args:
        fields: List of field names to normalize.
        lookup_fn: Optional callable(field, value) -> normalized_value.
                   Defaults to stripping whitespace and lowercasing strings.

    Returns:
        A generator transform function.
    """
    if lookup_fn is None:

        @functools.lru_cache(maxsize=1024)
        def _default_lookup(field, value):
            if isinstance(value, str):
                return value.strip().lower()
            return value

        cached_lookup = _default_lookup
    else:
        cached_lookup = functools.lru_cache(maxsize=1024)(lookup_fn)

    def _transform(iterable):
        for record in iterable:
            out = dict(record)
            for f in fields:
                if f in out:
                    out[f] = cached_lookup(f, out[f])
            yield out

    return _transform


def batch_transform(fn, batch_size=100):
    """Return a transform that applies fn to batches for efficiency.

    Collects items into batches, applies fn to each batch (which should
    return a list), and yields individual results.

    Args:
        fn: Callable that takes a list of records and returns a list of results.
        batch_size: Number of records per batch.

    Returns:
        A generator transform function.
    """

    def _transform(iterable):
        batch = []
        for item in iterable:
            batch.append(item)
            if len(batch) == batch_size:
                yield from fn(batch)
                batch = []
        if batch:
            yield from fn(batch)

    return _transform
