"""TTL-based LRU cache decorator using stdlib only."""

import time
import functools
from collections import OrderedDict


def ttl_cache(maxsize=128, ttl=60):
    """Decorator that caches function results with TTL and LRU eviction.

    Args:
        maxsize: Maximum number of cached entries before LRU eviction.
        ttl: Time-to-live in seconds for each cache entry.
    """

    def decorator(fn):
        cache = OrderedDict()  # key -> (result, timestamp)

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            key = (args, tuple(sorted(kwargs.items())))
            now = time.monotonic()

            if key in cache:
                result, ts = cache[key]
                if now - ts < ttl:
                    cache.move_to_end(key)
                    return result
                else:
                    del cache[key]

            result = fn(*args, **kwargs)
            cache[key] = (result, now)

            while len(cache) > maxsize:
                cache.popitem(last=False)

            return result

        wrapper.cache = cache
        wrapper.cache_clear = lambda: cache.clear()
        return wrapper

    return decorator
