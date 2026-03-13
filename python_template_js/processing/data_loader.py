"""Memory-efficient data loading using generators."""

import csv
import json
import io


def load_csv(source, encoding="utf-8"):
    """Yield rows from a CSV file one at a time as dicts.

    Args:
        source: File path (str) or file-like object.
        encoding: File encoding (default utf-8).

    Yields:
        dict for each row.
    """
    if isinstance(source, (str, bytes)):
        with open(source, newline="", encoding=encoding) as f:
            yield from csv.DictReader(f)
    else:
        yield from csv.DictReader(source)


def load_jsonl(source, encoding="utf-8"):
    """Yield parsed objects from a JSON-lines file one at a time.

    Args:
        source: File path (str) or file-like object.
        encoding: File encoding (default utf-8).

    Yields:
        Parsed JSON object for each line.
    """
    if isinstance(source, (str, bytes)):
        with open(source, encoding=encoding) as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)
    else:
        for line in source:
            line = line.strip() if isinstance(line, str) else line.decode(encoding).strip()
            if line:
                yield json.loads(line)


def load_chunked(iterable, chunk_size):
    """Yield lists of chunk_size items from any iterable.

    Args:
        iterable: Any iterable to chunk.
        chunk_size: Number of items per chunk.

    Yields:
        Lists of up to chunk_size items.
    """
    chunk = []
    for item in iterable:
        chunk.append(item)
        if len(chunk) == chunk_size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk
