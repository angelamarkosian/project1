"""Tests for the processing module."""

import io
import json
import time
import math

import pytest

from python_template_js.processing.cache import ttl_cache
from python_template_js.processing.data_loader import load_csv, load_jsonl, load_chunked
from python_template_js.processing.transformer import pipeline, normalize, batch_transform
from python_template_js.processing.aggregator import group_aggregate, StreamingStats, streaming_stats, top_n
from python_template_js.processing.exporter import BatchExporter


# ── Cache ────────────────────────────────────────────────────────────────

class TestTTLCache:
    def test_caches_result(self):
        call_count = 0

        @ttl_cache(maxsize=10, ttl=60)
        def expensive(x):
            nonlocal call_count
            call_count += 1
            return x * 2

        assert expensive(5) == 10
        assert expensive(5) == 10
        assert call_count == 1

    def test_evicts_expired(self):
        @ttl_cache(maxsize=10, ttl=0.05)
        def fn(x):
            return x

        fn(1)
        time.sleep(0.1)
        # After TTL, should recompute
        assert fn(1) == 1

    def test_lru_eviction(self):
        @ttl_cache(maxsize=2, ttl=60)
        def fn(x):
            return x

        fn(1)
        fn(2)
        fn(3)  # evicts 1
        assert len(fn.cache) == 2
        assert (1,) not in {k[0] for k in fn.cache}

    def test_cache_clear(self):
        @ttl_cache(maxsize=10, ttl=60)
        def fn(x):
            return x

        fn(1)
        fn.cache_clear()
        assert len(fn.cache) == 0


# ── Data Loader ──────────────────────────────────────────────────────────

class TestLoadCSV:
    def test_yields_dicts(self):
        data = io.StringIO("name,age\nAlice,30\nBob,25\n")
        rows = list(load_csv(data))
        assert rows == [{"name": "Alice", "age": "30"}, {"name": "Bob", "age": "25"}]

    def test_empty_file(self):
        data = io.StringIO("")
        assert list(load_csv(data)) == []


class TestLoadJsonl:
    def test_yields_objects(self):
        lines = '{"a": 1}\n{"a": 2}\n'
        rows = list(load_jsonl(io.StringIO(lines)))
        assert rows == [{"a": 1}, {"a": 2}]

    def test_skips_blank_lines(self):
        lines = '{"a": 1}\n\n{"a": 2}\n'
        rows = list(load_jsonl(io.StringIO(lines)))
        assert len(rows) == 2


class TestLoadChunked:
    def test_full_chunks(self):
        chunks = list(load_chunked(range(6), 3))
        assert chunks == [[0, 1, 2], [3, 4, 5]]

    def test_partial_last_chunk(self):
        chunks = list(load_chunked(range(5), 3))
        assert chunks == [[0, 1, 2], [3, 4]]

    def test_chunk_size_larger_than_data(self):
        chunks = list(load_chunked(range(2), 10))
        assert chunks == [[0, 1]]


# ── Transformer ──────────────────────────────────────────────────────────

class TestPipeline:
    def test_chains_transforms(self):
        def double(it):
            for x in it:
                yield x * 2

        def add_one(it):
            for x in it:
                yield x + 1

        result = list(pipeline([1, 2, 3], double, add_one))
        assert result == [3, 5, 7]

    def test_empty_input(self):
        def noop(it):
            yield from it

        assert list(pipeline([], noop)) == []


class TestNormalize:
    def test_default_strips_and_lowercases(self):
        records = [{"name": "  Alice  ", "city": " NYC "}]
        result = list(normalize(["name", "city"])(records))
        assert result == [{"name": "alice", "city": "nyc"}]

    def test_custom_lookup(self):
        def upper(field, val):
            return val.upper()

        records = [{"name": "alice"}]
        result = list(normalize(["name"], lookup_fn=upper)(records))
        assert result == [{"name": "ALICE"}]


class TestBatchTransform:
    def test_processes_in_batches(self):
        batch_sizes_seen = []

        def fn(batch):
            batch_sizes_seen.append(len(batch))
            return [x * 2 for x in batch]

        result = list(batch_transform(fn, batch_size=3)(range(7)))
        assert result == [0, 2, 4, 6, 8, 10, 12]
        assert batch_sizes_seen == [3, 3, 1]


# ── Aggregator ───────────────────────────────────────────────────────────

class TestGroupAggregate:
    def test_groups_and_aggregates(self):
        data = [
            {"cat": "a", "val": 1},
            {"cat": "a", "val": 2},
            {"cat": "b", "val": 10},
        ]
        results = list(group_aggregate(
            data,
            key_fn=lambda r: r["cat"],
            agg_fn=lambda k, grp: {"cat": k, "total": sum(r["val"] for r in grp)},
        ))
        assert results == [{"cat": "a", "total": 3}, {"cat": "b", "total": 10}]


class TestStreamingStats:
    def test_mean_and_std(self):
        stats = streaming_stats([2, 4, 4, 4, 5, 5, 7, 9])
        assert math.isclose(stats.mean, 5.0)
        assert math.isclose(stats.std, 2.0, rel_tol=0.01)
        assert stats.n == 8

    def test_single_value(self):
        stats = streaming_stats([42])
        assert stats.mean == 42.0
        assert stats.variance == 0.0

    def test_with_value_fn(self):
        data = [{"v": 10}, {"v": 20}]
        stats = streaming_stats(data, value_fn=lambda d: d["v"])
        assert stats.mean == 15.0


class TestTopN:
    def test_returns_top_n(self):
        assert top_n([3, 1, 4, 1, 5, 9, 2, 6], 3) == [9, 6, 5]

    def test_with_key(self):
        data = [{"name": "a", "score": 5}, {"name": "b", "score": 9}, {"name": "c", "score": 1}]
        result = top_n(data, 2, key=lambda d: d["score"])
        assert result[0]["name"] == "b"
        assert result[1]["name"] == "a"


# ── Exporter ─────────────────────────────────────────────────────────────

class TestBatchExporter:
    def test_jsonl_export(self):
        buf = io.StringIO()
        with BatchExporter(buf, fmt="jsonl", batch_size=2) as exp:
            exp.write({"a": 1})
            exp.write({"a": 2})
            exp.write({"a": 3})

        lines = buf.getvalue().strip().split("\n")
        assert len(lines) == 3
        assert json.loads(lines[0]) == {"a": 1}

    def test_csv_export(self):
        buf = io.StringIO()
        with BatchExporter(buf, fmt="csv", batch_size=10, fieldnames=["x", "y"]) as exp:
            exp.write({"x": 1, "y": 2})
            exp.write({"x": 3, "y": 4})

        buf.seek(0)
        lines = buf.read().strip().split("\n")
        assert lines[0] == "x,y"
        assert len(lines) == 3

    def test_flushes_on_exit(self):
        buf = io.StringIO()
        with BatchExporter(buf, fmt="jsonl", batch_size=1000) as exp:
            exp.write({"flushed": True})
        # batch_size=1000 but record should still be written on __exit__
        assert "flushed" in buf.getvalue()
