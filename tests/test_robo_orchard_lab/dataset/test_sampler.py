# Project RoboOrchard
#
# Copyright (c) 2024-2025 Horizon Robotics. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.

import numpy as np
import pyarrow as pa
import pytest
import torch

from robo_orchard_lab.dataset.sampler import (
    ChunkedIndiceTable,
    IndiceTable,
    IndiceTableSampler,
)


class TestIndiceTable:
    @pytest.mark.parametrize("chunked", [False, True])
    @pytest.mark.parametrize(
        "data", [list(range(10)), np.arange(10), torch.arange(10), 10]
    )
    def test_table_access(self, data, chunked):
        table = IndiceTable(data)
        if chunked:
            table = ChunkedIndiceTable(table, chunk_size=3)
        assert len(table) == 10
        assert [table[i] for i in (0, 5, 9, -1)] == [0, 5, 9, 9]
        assert list(table) == table.to_pylist() == list(range(10))

    def test_table_save(self, tmp_path):
        table = IndiceTable(list(range(10)))
        filepath = str(tmp_path / "indices.arrow")
        table.save_to_file(filepath)
        assert list(IndiceTable(filepath)) == list(range(10))
        assert table.indice_source == "memory"
        table.save_to_file(filepath, reload=True)
        assert table.indice_source != "memory"
        assert list(table) == list(range(10))

    @pytest.mark.parametrize("chunked", [False, True])
    def test_default_shuffle_draws_one_seed(self, chunked):
        table = IndiceTable(20)
        if chunked:
            table = ChunkedIndiceTable(table, chunk_size=3)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(31)
            seed = torch.empty((), dtype=torch.int64).random_().item()
            state = torch.get_rng_state()
            torch.default_generator.manual_seed(31)
            actual = table.shuffle()
            assert torch.equal(torch.get_rng_state(), state)
        expected = table.shuffle(torch.Generator().manual_seed(seed))
        assert list(actual) == list(expected)
        assert sorted(actual) == list(table) == list(range(20))

    @pytest.mark.parametrize("rows", [0, 7, 2_097_155])
    def test_streamed_native_plan_round_trip(self, rows, tmp_path):
        path = str(tmp_path / "plan.arrow")
        count = IndiceTable.save_index_stream(
            path, (index % 17 for index in range(rows))
        )
        assert count == rows
        table = IndiceTable(path)
        assert len(table) == rows
        column = table.table.column(0)
        assert [len(chunk) for chunk in column.chunks] == {
            0: [],
            7: [7],
            2_097_155: [2_097_152, 3],
        }[rows]
        np.testing.assert_array_equal(table.to_numpy(), np.arange(rows) % 17)

    @pytest.mark.parametrize("dtype", [pa.int64(), pa.uint64()])
    @pytest.mark.parametrize("reload", [False, True])
    def test_save_preserves_arrow_schema(self, dtype, reload, tmp_path):
        values = (
            [0, 2**63 + 7, 0] if dtype == pa.uint64() else [-1, 0, 2**63 - 1]
        )
        schema = pa.schema(
            [pa.field("row_ids", dtype, metadata={b"kind": b"anchor"})],
            metadata={b"source": b"fixture"},
        )
        table = IndiceTable(pa.table([values], schema=schema))
        original = table.table
        path = str(tmp_path / "indices.arrow")
        table.save_to_file(path, reload=reload)
        restored = IndiceTable(path)
        assert restored.table.schema.equals(schema, check_metadata=True)
        assert list(restored) == values
        if reload:
            assert table.indice_source.startswith("file://")
        else:
            assert table.table is original
        assert table.table.schema.equals(schema, check_metadata=True)

    def test_stream_failure_propagates_and_destination_can_be_reused(
        self, tmp_path
    ):
        def failed_stream():
            yield 1
            raise RuntimeError("fixture stream failure")

        path = str(tmp_path / "indices.arrow")
        with pytest.raises(RuntimeError, match="fixture stream failure"):
            IndiceTable.save_index_stream(path, failed_stream())
        assert IndiceTable.save_index_stream(path, iter([2, 1, 2])) == 3
        assert list(IndiceTable(path)) == [2, 1, 2]


class TestChunkedIndiceTable:
    @pytest.mark.parametrize("numpy_rng", [False, True])
    @pytest.mark.parametrize("size", [0, 1, 2, 8, 23])
    def test_shuffle_draws_in_output_order(self, size, numpy_rng):
        values = np.arange(size, dtype=np.uint64) % 11
        table = ChunkedIndiceTable(IndiceTable(values), chunk_size=4)
        chunks = [values[i : i + 4] for i in range(0, size, 4)]
        if numpy_rng:
            actual = np.random.default_rng(42)
            reference = np.random.default_rng(42)
        else:
            actual = torch.Generator().manual_seed(42)
            reference = torch.Generator().manual_seed(42)

        # A previous shuffle may have moved the short chunk.
        for _ in range(3):
            if chunks:
                if numpy_rng:
                    order = reference.permutation(len(chunks))
                    seed = reference.integers(np.iinfo(np.int64).max)
                else:
                    order = torch.randperm(len(chunks), generator=reference)
                    seed = torch.empty((), dtype=torch.int64).random_(
                        generator=reference
                    )
                rng = np.random.default_rng(int(seed))
                chunks = [rng.permutation(chunks[i]) for i in order]
            table = table.shuffle(actual)
            assert [list(c) for c in table.chunks] == [
                c.tolist() for c in chunks
            ]
            assert table.to_numpy().dtype == values.dtype
            assert table.chunk_size == min(4, size)
            if numpy_rng:
                assert (
                    actual.bit_generator.state == reference.bit_generator.state
                )
            else:
                assert torch.equal(actual.get_state(), reference.get_state())

    @pytest.mark.parametrize("numpy_rng", [False, True])
    def test_stream_matches_materialized_after_early_break(self, numpy_rng):
        def generator():
            if numpy_rng:
                return np.random.default_rng(17)
            return torch.Generator().manual_seed(17)

        # Cross a batch boundary, preserving repeated unsigned row IDs.
        values = np.arange(131085, dtype=np.uint64) % 90001 + np.uint64(2**63)
        column = pa.chunked_array(
            [values[:19], values[19:19], values[19:65539], values[65539:]]
        )
        table = ChunkedIndiceTable(IndiceTable(pa.table({"ids": column})), 8)
        shuffled = table.shuffle(generator())
        assert list(shuffled) == list(
            ChunkedIndiceTable(IndiceTable(values), 8).shuffle(generator())
        )
        table = shuffled
        actual, reference = generator(), generator()
        sampler = IndiceTableSampler(table, shuffle=True, generator=actual)
        expected = table.shuffle(reference)
        assert next(iter(sampler)) == expected[0]
        assert list(sampler) == list(table.shuffle(reference))
        assert sorted(expected) == sorted(values.tolist())

    @pytest.mark.parametrize("sizes", [[2, 1, 6, 3], [0, 0], [0, 3, 0, 1]])
    def test_prebuilt_chunks_keep_boundaries(self, sizes):
        chunks = [IndiceTable(n) for n in sizes]
        table = ChunkedIndiceTable(chunks, None)
        order = np.random.default_rng(9).permutation(len(chunks))
        shuffled = table.shuffle(np.random.default_rng(9))
        expected = [sizes[i] for i in order]
        assert shuffled.to_numpy().dtype == np.int64
        assert shuffled.chunk_size == max(expected[:2])
        assert [len(chunk) for chunk in shuffled.chunks] == expected

    def test_worker_shuffle_avoids_per_chunk_views(self, monkeypatch):
        def unexpected_slice(*args):
            raise AssertionError("constructed a per-chunk Arrow view")

        monkeypatch.setattr(IndiceTable, "take", unexpected_slice)
        monkeypatch.setattr(ChunkedIndiceTable, "shuffle", unexpected_slice)
        sampler = IndiceTableSampler(51, shuffle=True, shuffle_chunk_size=8)
        worker = sampler.shard(3, 1)
        assert worker.table[-1] == 33
        assert sorted(worker) == list(range(17, 34))

    @pytest.mark.parametrize("size", [0, 11])
    def test_operations_preserve_subclass(self, size):
        class CustomTable(ChunkedIndiceTable):
            pass

        table = CustomTable(IndiceTable(size), chunk_size=3)
        shuffled = table.shuffle(torch.Generator().manual_seed(31))
        assert isinstance(shuffled, CustomTable)
        assert sorted(shuffled) == list(range(size))
        if size:
            assert isinstance(shuffled.take(slice(1, 5)), CustomTable)
            assert isinstance(shuffled.shard(2, 1), CustomTable)

    @pytest.mark.parametrize("size", [0, 10])
    def test_subclass_observes_final_chunk_sizes_during_init(self, size):
        class Snapshot(ChunkedIndiceTable):
            def __init__(self, indice_table, chunk_size):
                super().__init__(indice_table, chunk_size)
                self.prebuilt = isinstance(indice_table, list)
                self.lengths = [len(c) for c in self.chunks]

        table = Snapshot(IndiceTable(size), chunk_size=4)
        order = np.random.default_rng(0).permutation(len(table.lengths))
        expected = [table.lengths[i] for i in order]
        shuffled = table.shuffle(np.random.default_rng(0))
        assert shuffled.prebuilt == bool(size)
        assert (
            shuffled.lengths == [len(c) for c in shuffled.chunks] == expected
        )
        assert shuffled.to_numpy().dtype == (np.int64 if size else np.uint64)

    def test_prebuilt_chunk_controls_row_access(self):
        class Reverse(IndiceTable):
            def __getitem__(self, index):
                return super().__getitem__(-index - 1)

        table = ChunkedIndiceTable(
            [IndiceTable(0), Reverse(4), Reverse(2)], None
        )
        assert list(table) == [3, 2, 1, 0, 1, 0]
        assert [table[0], table[4], table[-1]] == [3, 1, 0]
        with pytest.raises(IndexError):
            table[-7]

    def test_prebuilt_chunk_controls_its_own_permutation(self):
        class Paired(IndiceTable):
            def shuffle(self, generator=None):
                pairs = self.to_numpy().reshape(-1, 2)
                return Paired(pairs[generator.permutation(len(pairs))].ravel())

        table = ChunkedIndiceTable([Paired(4), Paired(4)], None)
        rng = np.random.default_rng(0)
        reference = np.random.default_rng(0)
        shuffled = table.shuffle(rng)
        order = reference.permutation(2)
        rows = np.arange(4).reshape(2, 2)
        chunks = [rows[reference.permutation(2)].ravel() for _ in range(2)]
        assert list(shuffled) == [v for i in order for v in chunks[i]]
        assert all(isinstance(chunk, Paired) for chunk in shuffled.chunks)
        assert rng.bit_generator.state == reference.bit_generator.state


class TestIndiceTableSampler:
    @pytest.mark.parametrize("size", [0, 5, 10])
    @pytest.mark.parametrize("chunk_size", [None, 3, 4])
    def test_ordered(self, size, chunk_size):
        rows = list(range(size))
        sampler = IndiceTableSampler(
            rows, shuffle=False, shuffle_chunk_size=chunk_size
        )
        assert len(sampler) == size
        assert list(sampler) == rows

    @pytest.mark.parametrize("chunk_size", [None, 3, 4])
    def test_shuffle(self, chunk_size):
        rows = list(range(10))
        sampler = IndiceTableSampler(
            rows,
            shuffle=True,
            shuffle_chunk_size=chunk_size,
            generator=torch.Generator().manual_seed(42),
        )
        if chunk_size is not None:
            assert isinstance(sampler.table, ChunkedIndiceTable)
            assert sampler.table.chunk_size == chunk_size
            assert (
                len(sampler.table.chunks)
                == (len(rows) + chunk_size - 1) // chunk_size
            )
        shuffled = list(sampler)
        assert sorted(shuffled) == rows
        assert shuffled != rows

    def test_shuffle_indices_updates_stored_order(self):
        generator = torch.Generator().manual_seed(42)
        expected = torch.randperm(10, generator=generator).tolist()
        sampler = IndiceTableSampler(
            10, shuffle=False, generator=generator.manual_seed(42)
        )
        sampler.shuffle_indices()
        assert list(sampler) == expected

    @pytest.mark.parametrize(
        "rows, contiguous, strategy, expected",
        [
            ([], True, None, [[], []]),
            (list(range(5)), True, None, [[0, 1, 2], [3, 4]]),
            (
                list(range(10)),
                True,
                None,
                [[0, 1, 2, 3], [4, 5, 6], [7, 8, 9]],
            ),
            (
                list(range(1, 11)),
                False,
                None,
                [[1, 4, 7, 10], [2, 5, 8], [3, 6, 9]],
            ),
            (11, False, None, [[0, 3, 6, 9], [1, 4, 7, 10], [2, 5, 8]]),
            (
                list(range(10)),
                True,
                "drop_last",
                [[0, 1, 2], [3, 4, 5], [6, 7, 8]],
            ),
            (
                list(range(10)),
                False,
                "drop_last",
                [[0, 3, 6], [1, 4, 7], [2, 5, 8]],
            ),
            (
                list(range(10)),
                True,
                "pad_last",
                [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 0, 1]],
            ),
            (
                list(range(10)),
                False,
                "pad_last",
                [[0, 3, 6, 9], [1, 4, 7, 0], [2, 5, 8, 1]],
            ),
        ],
    )
    def test_shards(self, rows, contiguous, strategy, expected):
        sampler = IndiceTableSampler(rows)
        for index, indices in enumerate(expected):
            shard = sampler.shard(
                len(expected),
                index,
                contiguous=contiguous,
                shard_strategy=strategy,
            )
            assert len(shard) == len(indices)
            assert list(shard) == indices
