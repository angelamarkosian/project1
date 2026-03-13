"""Buffered batch exporter for efficient output writing."""

import csv
import json
import io


class BatchExporter:
    """Write records in configurable batches instead of one at a time.

    Supports CSV and JSON-lines formats. Uses context manager for
    automatic flushing on exit.

    Args:
        dest: File path (str) or file-like object.
        fmt: Output format — "csv" or "jsonl".
        batch_size: Number of records to buffer before writing.
        fieldnames: Required for CSV format — list of column names.
    """

    def __init__(self, dest, fmt="jsonl", batch_size=100, fieldnames=None):
        self._dest = dest
        self._fmt = fmt
        self._batch_size = batch_size
        self._fieldnames = fieldnames
        self._buffer = []
        self._file = None
        self._owns_file = False

    def __enter__(self):
        if isinstance(self._dest, (str, bytes)):
            self._file = open(self._dest, "w", newline="", encoding="utf-8")
            self._owns_file = True
        else:
            self._file = self._dest
            self._owns_file = False

        if self._fmt == "csv" and self._fieldnames:
            writer = csv.DictWriter(self._file, fieldnames=self._fieldnames)
            writer.writeheader()

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.flush()
        if self._owns_file and self._file:
            self._file.close()
        return False

    def write(self, record):
        """Add a record to the buffer. Flushes when batch_size is reached."""
        self._buffer.append(record)
        if len(self._buffer) >= self._batch_size:
            self.flush()

    def flush(self):
        """Write all buffered records to the destination."""
        if not self._buffer:
            return

        if self._fmt == "jsonl":
            for record in self._buffer:
                self._file.write(json.dumps(record) + "\n")
        elif self._fmt == "csv":
            writer = csv.DictWriter(self._file, fieldnames=self._fieldnames)
            writer.writerows(self._buffer)

        self._buffer.clear()
