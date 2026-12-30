# Project RoboOrchard
#
# Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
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

"""Finite offload plans preserve sampling, ownership and reader lifetimes."""

import gc
import json
import multiprocessing as mp
import os
import pickle
import subprocess
import sys
import time
import weakref
from collections import Counter
from dataclasses import replace
from itertools import chain, islice
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest
import torch
from accelerate.data_loader import prepare_data_loader
from pydantic import PrivateAttr
from robo_orchard_core.utils.config import ClassType
from torch.utils.data import Dataset

from robo_orchard_lab.dataset.robot._prefetch import (
    DataloaderCloseReason,
    close_dataloader_resources,
)
from robo_orchard_lab.dataset.robot.dataset_ex import (
    BatchLoaderConfig,
    DataLoader,
    DatasetItem,
    DatasetItemGroup,
    DatasetWithIndices,
    DictIterableDataset,
    IterableWithLenDataset,
    ShardConfig,
    ShuffleConfig,
    _OffloadCursor,
)
from robo_orchard_lab.dataset.robot.sampling_strategy import (
    DefaultMixtureSamplingStrategy,
    DefaultMixtureSamplingStrategyConfig,
    MixtureSamplingView,
)
from robo_orchard_lab.dataset.sampler import ChunkedIndiceTable, IndiceTable

__all__ = []


def record_event(path, kind, source):
    if path:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.write(
                fd, (json.dumps([kind, source, os.getpid()]) + "\n").encode()
            )
        finally:
            os.close(fd)


class TrackedReader(Dataset):
    live = 0
    high_water = 0
    events: list[tuple] = []
    references: list[weakref.ReferenceType] = []

    def __init__(self, rows, source=0, log_path=None, fail_at=None):
        self.rows = rows
        self.source = source
        self.log_path = log_path
        self.fail_at = fail_at
        self.closed = False
        self.reads = []
        type(self).live += 1
        type(self).high_water = max(type(self).high_water, type(self).live)
        type(self).references.append(weakref.ref(self))
        type(self).events.append(("open", source))
        record_event(log_path, "open", source)

    def __len__(self):
        return self.rows

    def __getitem__(self, index):
        assert not self.closed
        if index == self.fail_at:
            raise RuntimeError("fixture read failure")
        return {"source": self.source, "row": index}

    def __getitems__(self, indices):
        self.reads.extend(indices)
        type(self).events.append(("read", self.source, tuple(indices)))
        return [self[index] for index in indices]

    def close(self):
        if not self.closed:
            self.closed = True
            type(self).live -= 1
            type(self).events.append(("close", self.source))
            record_event(self.log_path, "close", self.source)


class TrackedItem(DatasetItem[TrackedReader]):
    class_type: ClassType[TrackedReader] = TrackedReader
    rows: int
    source: int = 0
    root: str = ""
    split: str | None = None
    log_path: str | None = None
    fail_at: int | None = None
    pause_path: str | None = None
    count_reads: bool = False
    _selection_cache: IndiceTable | None = PrivateAttr(default=None)
    index_references: ClassVar[list[weakref.ReferenceType]] = []

    def _selection(self):
        if self.split is None:
            return None
        if self._selection_cache is None:
            self._selection_cache = IndiceTable(
                str(Path(self.root) / (self.split + ".arrow"))
            )
            self.index_references.append(weakref.ref(self._selection_cache))
        return self._selection_cache

    def get_dataset_row_num(self):
        selection = self._selection()
        if selection is not None:
            return len(selection)
        if self.count_reads:
            reader = self._create_dataset()
            try:
                return len(reader)
            finally:
                reader.close()
        return self.rows

    def _create_dataset(self):
        return TrackedReader(
            self.rows, self.source, self.log_path, self.fail_at
        )

    def create_dataset(self, shard_config):
        record_event(self.log_path, "base", self.source)
        selection = self._selection()
        if selection is None:
            view = super().create_dataset(shard_config)
        else:
            view = DatasetWithIndices(self._create_dataset(), selection)
            if self.is_sharded:
                view = view.shard(
                    self.num_shards, self.shard_id, **shard_config.to_dict()
                )
        if self.pause_path and Path(self.pause_path).exists():
            Path(self.pause_path + ".entered").touch()
            while Path(self.pause_path).exists():
                time.sleep(0.02)
        return view


class TrackedGroup(DatasetItemGroup):
    rows: int
    root: str

    def iter_dataset_items(self):
        for source, split in enumerate(("train", "val")):
            yield TrackedItem(
                rows=self.rows, source=source, root=self.root, split=split
            )


class TrackedMembers(DatasetItemGroup):
    members: list[TrackedItem]

    def iter_dataset_items(self):
        yield from self.members


class SamplingProbe(np.random.Generator):
    """Supply fixed residency uniforms and observe choice probabilities."""

    def __init__(self, priorities):
        super().__init__(np.random.PCG64(0))
        self.priorities = priorities
        self.random_sizes = []
        self.draws = []

    def random(self, size=None):
        self.random_sizes.append(size)
        assert size == len(self.priorities)
        return np.asarray(self.priorities, dtype=np.float64)

    def choice(self, size, *, p):
        assert len(p) == size
        self.draws.append(p.copy())
        return 0


def make_sampling_view(
    *,
    targets,
    logical_indices,
    pending_ids=(),
    active_ids=(),
    remaining_targets=None,
    residence_rows=None,
    segment_remaining=None,
    batch_size=1,
    initial_residency_slots=0,
):
    """Build the count-only read-only boundary used by policy unit tests."""
    return MixtureSamplingView(
        targets=tuple(targets),
        logical_indices=tuple(logical_indices),
        pending_ids=tuple(pending_ids),
        active_ids=tuple(active_ids),
        remaining_targets=MappingProxyType(
            dict(enumerate(targets))
            if remaining_targets is None
            else remaining_targets
        ),
        residence_rows=MappingProxyType(
            dict(enumerate(targets))
            if residence_rows is None
            else residence_rows
        ),
        segment_remaining=MappingProxyType(segment_remaining or {}),
        batch_size=batch_size,
        initial_residency_slots=initial_residency_slots,
        logical_names=tuple(
            str(idx) for idx in range(max(logical_indices, default=-1) + 1)
        ),
    )


@pytest.fixture(autouse=True)
def reader_tracking():
    TrackedReader.live = 0
    TrackedReader.high_water = 0
    TrackedReader.events = []
    TrackedReader.references = []
    TrackedItem.index_references = []
    yield
    assert TrackedReader.live == 0


def flatten(batches):
    return [
        (source, row)
        for batch in batches
        for source, row in zip(
            batch["source"].tolist(), batch["row"].tolist(), strict=True
        )
    ]


def consume_item(item, cache):
    list(DictIterableDataset([item], offload_num_batches=2, offload_dir=cache))


class TestIterationSources:
    @pytest.mark.parametrize("offload", [None, 2])
    def test_item_builds_each_selected_plan_once(self, offload, tmp_path):
        """Rank views, cache hits and recovery all use the item hook."""
        calls = []

        class CustomTable(ChunkedIndiceTable):
            def shuffle(self, generator=None):
                calls.append(self.to_pylist())
                return super().shuffle(generator)

        class Item(TrackedItem):
            def create_iterable_dataset(self, view, **kwargs):
                return IterableWithLenDataset(
                    dataset=view.dataset,
                    indices=CustomTable(
                        view.indices, kwargs["shuffle"].chunk_size
                    ),
                    **kwargs,
                )

        anchors = [12, 0, 7, 3, 15, 6, 1, 18, 10, 8, 2, 16]
        IndiceTable(anchors).save_to_file(str(tmp_path / "train.arrow"))
        dataset = DictIterableDataset(
            [Item(rows=20, root=str(tmp_path), split="train")],
            shuffle=ShuffleConfig(shuffle=True, chunk_size=2),
            offload_num_batches=offload,
            offload_dir=str(tmp_path),
            seed=42,
        ).shard(2, 1)
        loader = DataLoader(dataset, batch_size=1)
        expected = anchors[6:]
        for _ in range(2):
            rows = [row for _, row in flatten(loader)]
            assert sorted(rows) == sorted(expected)
        iterator = iter(loader)
        next(iterator)
        state = loader.state_dict()
        iterator.close()
        assert state["recovery"]["strategy"] == "index"
        loader.load_state_dict(state)
        suffix = flatten(loader)
        assert len(suffix) == len(expected) - 1
        assert all(row in expected for _, row in suffix)
        assert calls == [expected] * 3 + [list(range(len(expected)))]

    @pytest.mark.parametrize("offload", [None, 2])
    def test_item_hook_failure_closes_reader(self, offload, tmp_path):
        class Item(TrackedItem):
            def create_iterable_dataset(self, view, **kwargs):
                assert TrackedReader.live == 1
                raise RuntimeError("failed to build selected iterator")

        dataset = DictIterableDataset(
            [Item(rows=5)],
            offload_num_batches=offload,
            offload_dir=str(tmp_path),
        )
        with pytest.raises(RuntimeError, match="failed to build selected"):
            next(iter(dataset))
        assert TrackedReader.live == 0

    @pytest.mark.parametrize("offload", [False, True])
    def test_factory_keeps_readers_plans_and_rng_lazy(self, offload, tmp_path):
        cache = tmp_path / "cache"
        generator = torch.Generator().manual_seed(17)
        dataset = DictIterableDataset(
            [TrackedItem(rows=12)],
            generator=generator,
            offload_num_batches=1 if offload else None,
            offload_dir=str(cache),
        )
        _ = dataset.total_iterator_length
        before = generator.get_state().clone()
        global_before = torch.get_rng_state().clone()

        with dataset._iteration_sources() as (make_iter, cursors, targets):
            assert targets == [12]
            iterator = make_iter(0)
            assert iterator is not None
            assert TrackedReader.events == []
            assert not list(cache.glob("**/*.arrow"))
            assert torch.equal(generator.get_state(), before)
            assert torch.equal(torch.get_rng_state(), global_before)
            if offload:
                assert cursors is not None
                assert not cursors[0].initialized
            else:
                assert cursors is None
            iterator.close()

        assert not list(cache.glob("*/iteration-*"))
        assert cache.exists() == offload

    @pytest.mark.parametrize("offload", [False, True])
    def test_empty_worker_admission_keeps_original_mode_rules(
        self, offload, tmp_path, monkeypatch
    ):
        generator = torch.Generator().manual_seed(17)
        dataset = DictIterableDataset(
            [TrackedItem(rows=1)],
            generator=generator,
            offload_num_batches=1 if offload else None,
            offload_dir=str(tmp_path),
        )
        _ = dataset.total_iterator_length
        before = generator.get_state().clone()
        monkeypatch.setattr(
            torch.utils.data,
            "get_worker_info",
            lambda: SimpleNamespace(num_workers=2, id=1),
        )

        with dataset._iteration_sources() as (make_iter, cursors, targets):
            iterator = make_iter(0)
            if offload:
                assert cursors is not None and cursors[0].exhausted
                assert iterator is None
            else:
                assert iterator is not None
                iterator.close()
            assert TrackedReader.events == []
            assert not list(tmp_path.glob("**/*.arrow"))
            assert torch.equal(generator.get_state(), before)

    @pytest.mark.parametrize("offload", [False, True])
    @pytest.mark.parametrize(
        "outcome",
        ["exhaustion", "early_close", "read_failure", "close_failure"],
    )
    def test_directory_cleanup_follows_successful_reader_cleanup(
        self, offload, outcome, tmp_path, monkeypatch
    ):
        import shutil

        cache = tmp_path / "cache"
        dataset = DictIterableDataset(
            [
                TrackedItem(
                    rows=4, fail_at=1 if outcome == "read_failure" else None
                ),
                TrackedItem(rows=3, source=1),
            ],
            max_dataset_concurrency=1,
            offload_num_batches=1 if offload else None,
            offload_dir=str(cache),
        )
        original_close = TrackedReader.close
        original_rmtree = shutil.rmtree
        removed = []

        def checked_close(reader):
            if offload:
                assert list(cache.glob("*/iteration-*"))
            original_close(reader)
            if outcome == "close_failure":
                raise OSError("fixture close failure")

        def checked_rmtree(path, *args, **kwargs):
            assert TrackedReader.live == 0
            removed.append(str(path))
            return original_rmtree(path, *args, **kwargs)

        monkeypatch.setattr(TrackedReader, "close", checked_close)
        monkeypatch.setattr(shutil, "rmtree", checked_rmtree)
        iterator = iter(dataset)
        if outcome == "read_failure":
            with pytest.raises(RuntimeError, match="fixture read failure"):
                list(iterator)
        elif outcome == "close_failure":
            with pytest.raises(OSError, match="fixture close failure"):
                list(iterator)
        elif outcome == "early_close":
            assert next(iterator) == {"source": 0, "row": 0}
            iterator.close()
        else:
            assert Counter(
                (row["source"], row["row"]) for row in iterator
            ) == {
                **{(0, index): 1 for index in range(4)},
                **{(1, index): 1 for index in range(3)},
            }

        assert TrackedReader.live == 0
        assert len(removed) == int(offload and outcome == "exhaustion")
        assert bool(list(cache.glob("*/iteration-*"))) == (
            offload and outcome != "exhaustion"
        )

    @pytest.mark.parametrize("offload", [False, True])
    @pytest.mark.parametrize("prefetch", [False, True])
    @pytest.mark.parametrize(
        "outcome",
        [
            "early_close",
            "read_failure",
            "close_failure",
            "early_close_with_close_failure",
            "read_failure_with_close_failure",
        ],
    )
    def test_interruption_closes_all_resident_readers(
        self, offload, prefetch, outcome, tmp_path, monkeypatch, caplog
    ):
        from robo_orchard_lab.dataset.robot import dataset_ex

        # Admit both sources, then advance each once before arming failures.
        choices = iter([0, 1])
        prefetchers = []
        original_prefetch = dataset_ex.create_prefetch_iterator

        def track_prefetch(*args, **kwargs):
            iterator = original_prefetch(*args, **kwargs)
            prefetchers.append(iterator)
            return iterator

        monkeypatch.setattr(
            dataset_ex, "create_prefetch_iterator", track_prefetch
        )
        dataset = DictIterableDataset(
            [TrackedItem(rows=128, source=source) for source in range(2)],
            max_dataset_concurrency=2,
            shuffle=ShuffleConfig(
                shuffle=True, chunk_size=1 if prefetch else None
            ),
            generator=torch.Generator().manual_seed(17),
            offload_num_batches=64 if offload else None,
            offload_dir=str(tmp_path),
        )
        monkeypatch.setattr(
            DefaultMixtureSamplingStrategy,
            "choose_active",
            lambda self, view: next(choices, view.active_ids[0]),
        )
        iterator = iter(dataset)
        try:
            first_source = next(iterator)["source"]
            assert next(iterator)["source"] != first_source
            assert TrackedReader.live == TrackedReader.high_water == 2
            assert len(prefetchers) == (2 if prefetch else 0)
            assert all(
                entry._producer_thread.is_alive() for entry in prefetchers
            )

            primary = RuntimeError("armed read failure")
            secondary = OSError("armed close failure")
            original_getitems = TrackedReader.__getitems__
            original_close = TrackedReader.close
            close_attempts = []

            def checked_getitems(reader, indices):
                if reader.source == first_source and outcome.startswith(
                    "read_failure"
                ):
                    raise primary
                return original_getitems(reader, indices)

            def checked_close(reader):
                if offload:
                    assert list(tmp_path.glob("*/iteration-*"))
                close_attempts.append(reader.source)
                original_close(reader)
                if reader.source == first_source and outcome.endswith(
                    "close_failure"
                ):
                    raise secondary

            monkeypatch.setattr(
                TrackedReader, "__getitems__", checked_getitems
            )
            monkeypatch.setattr(TrackedReader, "close", checked_close)
            if outcome.startswith("early_close"):
                iterator.close()
            elif outcome.startswith("read_failure"):
                with pytest.raises(RuntimeError) as error:
                    list(iterator)
                assert error.value is primary
            else:
                with pytest.raises(OSError) as error:
                    list(iterator)
                assert error.value is secondary

            assert Counter(close_attempts) == {0: 1, 1: 1}
            assert TrackedReader.live == 0
            assert bool(list(tmp_path.glob("*/iteration-*"))) == offload
            if "with_close_failure" in outcome:
                assert any(
                    record.exc_info and record.exc_info[1] is secondary
                    for record in caplog.records
                )
            for entry in prefetchers:
                # A producer error reaches the consumer before its finalizer
                # necessarily finishes; verify bounded eventual shutdown.
                entry._producer_thread.join(timeout=2)
                assert not entry._producer_thread.is_alive()
                assert not entry._state.incoming_queue
                assert not entry._ready_queue
                assert not entry._shuffle_reservoir
                assert not entry._shuffle_pending_incoming
        finally:
            iterator.close()


class TestOffloadCursor:
    @pytest.mark.parametrize(
        "outcome",
        ["exhaustion", "early_close", "read_failure", "close_failure"],
    )
    def test_segment_commits_only_after_successful_cleanup(
        self, outcome, tmp_path, monkeypatch
    ):
        cursor = _OffloadCursor(
            cache_root=str(tmp_path),
            plan_path=str(tmp_path / "plan.arrow"),
            total_rows=12,
            segment_rows=4,
        )
        original_close = TrackedReader.close

        def checked_close(reader):
            assert cursor.cursor == 0
            original_close(reader)
            if outcome == "close_failure":
                raise OSError("fixture close failure")

        monkeypatch.setattr(TrackedReader, "close", checked_close)
        generator = torch.Generator().manual_seed(17)
        before = generator.get_state().clone()
        iterator = cursor.iter_segment(
            TrackedItem(
                rows=12, fail_at=2 if outcome == "read_failure" else None
            ),
            shard_kwargs=ShardConfig(),
            shuffle=ShuffleConfig(shuffle=False),
            generator=generator,
            batch_loader_kwargs=None,
            resample_ratio=1.0,
            expected_rows=12,
        )
        assert TrackedReader.events == []
        assert not Path(cursor.plan_path).exists()
        assert torch.equal(generator.get_state(), before)

        if outcome == "read_failure":
            with pytest.raises(RuntimeError, match="fixture read failure"):
                list(iterator)
        elif outcome == "close_failure":
            with pytest.raises(OSError, match="fixture close failure"):
                list(iterator)
        elif outcome == "early_close":
            assert next(iterator) == {"source": 0, "row": 0}
            assert cursor.cursor == 0
            iterator.close()
        else:
            assert [row["row"] for row in iterator] == [0, 1, 2, 3]

        assert cursor.cursor == (4 if outcome == "exhaustion" else 0)
        assert not cursor.exhausted
        assert TrackedReader.live == 0
        assert Path(cursor.plan_path).is_file()

    def test_completed_segments_release_readers_and_index_tables(
        self, tmp_path, monkeypatch
    ):
        index_references = []
        original_init = IndiceTable.__init__

        def track_indices(table, *args, **kwargs):
            original_init(table, *args, **kwargs)
            index_references.append(weakref.ref(table))

        monkeypatch.setattr(IndiceTable, "__init__", track_indices)
        cursor = _OffloadCursor(
            cache_root=str(tmp_path),
            plan_path=str(tmp_path / "plan.arrow"),
            total_rows=12,
            segment_rows=4,
        )
        for start in (0, 4, 8):
            iterator = cursor.iter_segment(
                TrackedItem(rows=12),
                shard_kwargs=ShardConfig(),
                shuffle=ShuffleConfig(shuffle=False),
                generator=torch.Generator().manual_seed(17),
                batch_loader_kwargs=None,
                resample_ratio=1.0,
                expected_rows=12,
            )
            assert [row["row"] for row in iterator] == list(
                range(start, start + 4)
            )
            assert cursor.cursor == start + 4
            assert TrackedReader.live == 0
            gc.collect()
            assert all(ref() is None for ref in TrackedReader.references)
            assert all(ref() is None for ref in index_references)
        assert index_references
        assert cursor.exhausted


class TestOffloadPlans:
    @pytest.mark.parametrize("numpy_rng", [False, True])
    @pytest.mark.parametrize("chunk_size", [None, 3, 7])
    @pytest.mark.parametrize("ratio", [0.5, 1.0, 2.5])
    @pytest.mark.parametrize("batched", [False, True])
    def test_complete_shuffle_before_finite_reads(
        self, numpy_rng, chunk_size, ratio, batched, tmp_path
    ):
        reference_reader = TrackedReader(23)
        reader = TrackedReader(23)
        config = ShuffleConfig(shuffle=True, chunk_size=chunk_size)
        try:
            expected = list(
                IterableWithLenDataset(
                    reference_reader,
                    shuffle=config,
                    generator=np.random.default_rng(17)
                    if numpy_rng
                    else torch.Generator().manual_seed(17),
                    resample_ratio=ratio,
                )
            )
            iterable = IterableWithLenDataset(
                reader,
                shuffle=config,
                generator=np.random.default_rng(17)
                if numpy_rng
                else torch.Generator().manual_seed(17),
                resample_ratio=ratio,
                batch_loader_kwargs=BatchLoaderConfig(batch_size=4)
                if batched
                else None,
            )
            stream, reservoir = iterable._prepare_worker_index_stream()
            path = str(tmp_path / "plan.arrow")
            assert IndiceTable.save_index_stream(path, stream) == len(expected)
            plan = IndiceTable(path)
            assert list(plan) == reference_reader.reads
            actual = []
            for start in range(0, len(plan), 8):
                prepared = IterableWithLenDataset(
                    reader,
                    indices=plan.take(slice(start, start + 8)),
                    generator=reservoir,
                    batch_loader_kwargs=iterable.batch_loader_kwargs,
                )
                prepared._prepared_indices = True
                prepared._shuffle_config = config
                part = list(prepared)
                actual.extend(
                    flatten(part)
                    if batched
                    else [(row["source"], row["row"]) for row in part]
                )
            assert reader.reads == reference_reader.reads
            assert Counter(actual) == Counter(
                (row["source"], row["row"]) for row in expected
            )
        finally:
            reference_reader.close()
            reader.close()

    @pytest.mark.parametrize("shuffle", [False, True])
    @pytest.mark.parametrize("batched", [False, True])
    @pytest.mark.parametrize("drop_last", [False, True])
    def test_modes_counts_and_residency(
        self, shuffle, batched, drop_last, tmp_path
    ):
        dataset = DictIterableDataset(
            [TrackedItem(rows=23), TrackedItem(rows=11, source=1)],
            shuffle=ShuffleConfig(
                shuffle=shuffle, chunk_size=3, prefetch_factor=3
            ),
            max_dataset_concurrency=1,
            offload_num_batches=2,
            offload_dir=str(tmp_path),
        )
        loader = DataLoader(
            dataset,
            batch_size=3,
            drop_last=drop_last,
            use_dataset_side_batching=batched,
        )
        batches = list(loader)
        assert len(loader) == len(batches)
        counts = Counter(source for source, _ in flatten(batches))
        assert sum(counts.values()) == (
            30 if drop_last and batched else 33 if drop_last else 34
        )
        if not drop_last:
            assert counts == {0: 23, 1: 11}
        assert TrackedReader.high_water == 1
        assert not list(tmp_path.glob("*/iteration-*"))
        assert len(list(tmp_path.glob("*/base/*.arrow"))) == 2
        gc.collect()
        assert all(ref() is None for ref in TrackedReader.references)

    def test_rotation_bounds_input_before_virtual_prefetch(self, tmp_path):
        dataset = DictIterableDataset(
            [TrackedItem(rows=17), TrackedItem(rows=17, source=1)],
            max_dataset_concurrency=1,
            offload_num_batches=2,
            offload_dir=str(tmp_path),
        )
        iterator = iter(dataset)
        try:
            assert next(iterator) == {"source": 0, "row": 0}
            assert [
                event for event in TrackedReader.events if event[0] == "read"
            ] == [("read", 0, (0, 1))]
            assert next(iterator)["source"] == 0
            assert next(iterator)["source"] == 1
            assert TrackedReader.events[:4] == [
                ("open", 0),
                ("read", 0, (0, 1)),
                ("close", 0),
                ("open", 1),
            ]
        finally:
            iterator.close()
        assert TrackedReader.live == 0
        assert len(list(tmp_path.glob("*/iteration-*"))) == 1

    @pytest.mark.parametrize("value", [0, -1, True, 1.5])
    def test_invalid_residency(self, value):
        with pytest.raises(ValueError, match="positive integer"):
            DictIterableDataset([], offload_num_batches=value)

    def test_read_failure_retains_only_owned_files(self, tmp_path):
        dataset = DictIterableDataset(
            [TrackedItem(rows=12, fail_at=3)],
            offload_num_batches=2,
            offload_dir=str(tmp_path),
        )
        with pytest.raises(RuntimeError, match="fixture read failure"):
            list(dataset)
        assert len(list(tmp_path.glob("*/iteration-*"))) == 1
        assert len(list(tmp_path.glob("*/base/*.arrow"))) == 1

    def test_metadata_queries_do_not_open_reader_outside_full_pool(
        self, tmp_path
    ):
        dataset = DictIterableDataset(
            [TrackedItem(rows=17, count_reads=True)],
            max_dataset_concurrency=1,
            offload_num_batches=2,
            offload_dir=str(tmp_path),
        )
        iterator = iter(dataset)
        try:
            next(iterator)
            assert TrackedReader.live == 1
            assert dataset.total_dataset_length == 17
            assert dataset.get_total_batch_num(0, 3, False) == 6
            assert "total" in dataset.summary()
            assert TrackedReader.high_water == 1
        finally:
            iterator.close()


class _ProcessIdentityTransform:
    def __init__(self):
        self.calls = 0

    def __call__(self, row):
        self.calls += 1
        return {
            "value": row["value"],
            "owner_id": id(self),
            "pid": os.getpid(),
            "call": self.calls,
        }


@pytest.fixture()
def tiny_rodataset_roots(tmp_path, monkeypatch):
    import datasets

    from robo_orchard_lab.dataset.robot.packaging import (
        DataFrame,
        DatasetPackaging,
        EpisodeData,
        EpisodeMeta,
        EpisodePackaging,
    )

    class Rows(EpisodePackaging):
        @property
        def features(self):
            return datasets.Features({"value": datasets.Value("int64")})

        def generate_episode_meta(self):
            return EpisodeMeta(episode=EpisodeData())

        def generate_frames(self):
            for index in range(5):
                yield DataFrame(features={"value": index})

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    roots = [str(tmp_path / name) for name in ("source-a", "source-b")]
    for root in roots:
        episode = Rows()
        DatasetPackaging(episode.features, database_driver="sqlite").packaging(
            [episode], root, fail_fast=True
        )
    return roots


class TestOffloadIdentity:
    @pytest.mark.parametrize("offload", [False, True])
    @pytest.mark.parametrize("grouped", [False, True])
    @pytest.mark.parametrize(
        "outcome", ["exhaustion", "early_close", "read_failure"]
    )
    def test_prewarmed_input_selection_is_not_retained(
        self, offload, grouped, outcome, tmp_path
    ):
        class ExplicitGroup(DatasetItemGroup):
            members: list[TrackedItem]

            def iter_dataset_items(self):
                for item in self.members:
                    yield item.replace()

        anchors = list(range(1, 16, 2))
        IndiceTable(anchors).save_to_file(str(tmp_path / "train.arrow"))

        def make_mixture():
            item = TrackedItem(
                rows=16,
                root=str(tmp_path),
                split="train",
                fail_at=3 if outcome == "read_failure" else None,
            )
            assert item.get_dataset_row_num() == len(anchors)
            original_selection = item._selection_cache
            selection_ref = weakref.ref(original_selection)
            source = ExplicitGroup(members=[item]) if grouped else item
            dataset = DictIterableDataset(
                [source],
                offload_num_batches=2 if offload else None,
                offload_dir=str(tmp_path / "offload"),
            )
            assert item._selection_cache is original_selection
            if not offload:
                assert dataset.logical_dataset_items[0] is source
            return dataset, selection_ref

        dataset, selection_ref = make_mixture()
        gc.collect()
        assert (selection_ref() is None) == offload
        assert dataset.total_iterator_length == len(anchors)
        iterator = iter(dataset)
        try:
            if outcome == "read_failure":
                with pytest.raises(RuntimeError, match="fixture read failure"):
                    list(iterator)
            elif outcome == "early_close":
                assert next(iterator) == {"source": 0, "row": anchors[0]}
            else:
                assert [row["row"] for row in iterator] == anchors
        finally:
            iterator.close()
        gc.collect()
        assert (selection_ref() is None) == offload
        assert TrackedReader.live == 0

    def test_default_key_describes_base_selection_without_materializing(self):
        item = TrackedItem(rows=7)
        key = item.get_index_cache_key()
        assert isinstance(key, str)
        assert (
            key == item.replace(name="view").shard(3, 1).get_index_cache_key()
        )
        assert key != item.replace(rows=8).get_index_cache_key()
        assert key != item.replace(split="train").get_index_cache_key()
        item._selection_cache = IndiceTable([2, 4])
        assert key == item.get_index_cache_key()
        assert not TrackedReader.events
        assert not TrackedItem.index_references

    def test_default_key_is_stable_across_process_hash_seeds(self):
        code = (
            "from robo_orchard_lab.dataset.robot import RODatasetItem; "
            "print(RODatasetItem(dataset_path='source').get_index_cache_key())"
        )
        keys = [
            subprocess.check_output(
                [sys.executable, "-c", code],
                env={**os.environ, "PYTHONHASHSEED": seed},
                text=True,
                timeout=30,
            ).strip()
            for seed in ("1", "987")
        ]
        assert keys[0] == keys[1]

    def test_custom_key_supports_opaque_configuration(self, tmp_path):
        class OpaqueItem(TrackedItem):
            payload: object

            def get_index_cache_key(self) -> str:
                return f"fixture:v1/../\n{self.rows}:{self.source}"

        for payload in (object(), lambda value: value):
            item = OpaqueItem(rows=7, payload=payload)
            dataset = DictIterableDataset(
                [item], offload_num_batches=1, offload_dir=str(tmp_path)
            )
            assert [row["row"] for row in dataset] == list(range(7))
        assert len(list(tmp_path.glob("*/base/*.arrow"))) == 1

    @pytest.mark.parametrize("value", [None, 42, b"bytes", {}])
    def test_invalid_key_rejected_before_reader_creation(
        self, value, tmp_path
    ):
        class InvalidKeyItem(TrackedItem):
            def get_index_cache_key(self) -> str:
                return value

        dataset = DictIterableDataset(
            [InvalidKeyItem(rows=3)],
            offload_num_batches=1,
            offload_dir=str(tmp_path),
        )
        with pytest.raises(TypeError, match="get_index_cache_key"):
            list(dataset)
        assert not TrackedReader.events

    def test_relative_selection_paths_include_resolution_context(
        self, tmp_path, monkeypatch
    ):
        cache = tmp_path / "offload"
        for name, anchors in (("run-a", [1, 3]), ("run-b", [2, 4])):
            root = tmp_path / name
            root.mkdir()
            IndiceTable(anchors).save_to_file(str(root / "train.arrow"))
            monkeypatch.chdir(root)
            dataset = DictIterableDataset(
                [TrackedItem(rows=12, root=".", split="train")],
                offload_num_batches=1,
                offload_dir=str(cache),
            )
            assert [row["row"] for row in dataset] == anchors
        assert len(list(cache.glob("*/base/*.arrow"))) == 2

    def test_local_config_subclass_keeps_its_known_type(self, tmp_path):
        class LocalItem(TrackedItem):
            pass

        dataset = DictIterableDataset(
            [LocalItem(rows=4)],
            offload_num_batches=1,
            offload_dir=str(tmp_path),
        )
        assert [row["row"] for row in dataset] == [0, 1, 2, 3]

    def test_split_identity_and_count_cache_lifetime(self, tmp_path):
        IndiceTable([1, 3, 8, 11]).save_to_file(str(tmp_path / "train.arrow"))
        IndiceTable([2, 9]).save_to_file(str(tmp_path / "val.arrow"))
        group = TrackedGroup(rows=12, root=str(tmp_path))
        cache = tmp_path / "offload"
        dataset = DictIterableDataset(
            [group], offload_num_batches=1, offload_dir=str(cache)
        )
        assert dataset.total_dataset_length == 6
        assert dataset.total_iterator_length == 6
        assert dataset.get_total_batch_num(2, 2, False) == 4
        assert "total" in dataset.summary()
        assert all(
            item._selection_cache is None for item in dataset.dataset_items
        )
        assert [(row["source"], row["row"]) for row in dataset] == [
            (0, 1),
            (1, 2),
            (0, 3),
            (1, 9),
            (0, 8),
            (0, 11),
        ]
        assert len(list(cache.glob("*/base/*.arrow"))) == 2
        gc.collect()
        assert all(ref() is None for ref in TrackedItem.index_references)

    def test_duplicate_items_share_base_but_not_progress(self, tmp_path):
        log = str(tmp_path / "events.jsonl")
        item = TrackedItem(rows=9, log_path=log)
        dataset = DictIterableDataset(
            [item, item], offload_num_batches=2, offload_dir=str(tmp_path)
        )
        for _ in range(2):
            assert Counter(row["row"] for row in dataset) == {
                row: 2 for row in range(9)
            }
        events = [
            json.loads(line) for line in Path(log).read_text().splitlines()
        ]
        assert sum(kind == "base" for kind, *_ in events) == 1
        assert len(list(tmp_path.glob("*/base/*.arrow"))) == 1

    @pytest.mark.parametrize("workers", [0, 1, 2])
    @pytest.mark.parametrize("batched", [False, True])
    def test_rank_and_worker_ownership(self, workers, batched, tmp_path):
        combined = []
        for rank in range(2):
            dataset = DictIterableDataset(
                [TrackedItem(rows=23)],
                shuffle=True,
                shard_kwargs=ShardConfig(shard_strategy=None),
                offload_num_batches=1,
                offload_dir=str(tmp_path),
            ).shard(2, rank)
            loader = DataLoader(
                dataset,
                batch_size=3,
                num_workers=workers,
                multiprocessing_context="spawn" if workers else None,
                use_dataset_side_batching=batched,
            )
            batches = list(loader)
            assert len(batches) == len(loader)
            combined.extend(row for _, row in flatten(batches))
        assert Counter(combined) == {row: 1 for row in range(23)}
        assert len(list(tmp_path.glob("*/base/*.arrow"))) == 1

    def test_persistent_workers_reset_and_publish_once(self, tmp_path):
        log = str(tmp_path / "events.jsonl")
        dataset = DictIterableDataset(
            [TrackedItem(rows=31, log_path=log)],
            shuffle=ShuffleConfig(
                shuffle=True, chunk_size=5, prefetch_factor=2
            ),
            offload_num_batches=2,
            offload_dir=str(tmp_path),
        )
        loader = DataLoader(
            dataset,
            batch_size=3,
            num_workers=2,
            multiprocessing_context="spawn",
            persistent_workers=True,
        )
        try:
            epochs = [flatten(list(loader))]
            loader.dataset.set_epoch(1)
            epochs.append(flatten(list(loader)))
            for epoch in epochs:
                assert Counter(row for _, row in epoch) == {
                    row: 1 for row in range(31)
                }
            assert epochs[0] != epochs[1]
            assert not list(tmp_path.glob("*/iteration-*"))
        finally:
            close_dataloader_resources(
                loader,
                loader._iterator,
                reason=DataloaderCloseReason.TRAINER_TEARDOWN,
            )
        events = [
            json.loads(line) for line in Path(log).read_text().splitlines()
        ]
        assert sum(kind == "base" for kind, *_ in events) == 1
        assert sum(kind == "open" for kind, *_ in events) == sum(
            kind == "close" for kind, *_ in events
        )

    @pytest.mark.parametrize("strategy", [None, "pad_last", "drop_last"])
    @pytest.mark.parametrize("batched", [False, True])
    def test_static_rank_shards_and_resampling(
        self, strategy, batched, tmp_path
    ):
        for rank in range(2):
            item = TrackedItem(rows=29).shard(2, 1)
            kwargs = dict(
                datasets=[item],
                shard_kwargs=ShardConfig(shard_strategy=strategy),
                shuffle=True,
                generator=torch.Generator().manual_seed(29),
                resample_ratios=2.5,
            )
            reference = DictIterableDataset(**kwargs).shard(2, rank)
            offloaded = DictIterableDataset(
                **kwargs, offload_num_batches=1, offload_dir=str(tmp_path)
            ).shard(2, rank)
            rows = flatten(
                list(
                    DataLoader(
                        offloaded,
                        batch_size=4,
                        use_dataset_side_batching=batched,
                    )
                )
            )
            baseline = list(reference)
            assert len(rows) == len(baseline)
            assert {row for _, row in rows} == {row["row"] for row in baseline}

    @pytest.mark.parametrize("rows", [0, 1, 2])
    def test_empty_tiny_worker_targets(self, rows, tmp_path):
        dataset = DictIterableDataset(
            [TrackedItem(rows=rows)],
            shuffle=True,
            resample_ratios=0.5,
            offload_num_batches=2,
            offload_dir=str(tmp_path),
        )
        loader = DataLoader(
            dataset,
            batch_size=8,
            num_workers=2,
            multiprocessing_context="spawn",
        )
        assert sum(len(batch["row"]) for batch in loader) == round(rows * 0.5)

    def test_default_temp_directory_and_disabled_path(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
        ordinary = DictIterableDataset([TrackedItem(rows=7)])
        assert len(list(ordinary)) == 7
        assert not list(tmp_path.iterdir())
        offloaded = DictIterableDataset(
            [TrackedItem(rows=7)], offload_num_batches=2
        )
        assert len(list(offloaded)) == 7
        assert (
            len(list(tmp_path.glob("robo-orchard-offload-*/*/base/*.arrow")))
            == 1
        )

    @pytest.mark.parametrize("use_group", [False, True])
    def test_real_rodataset_callable_transform_and_reopen(
        self, tmp_path, monkeypatch, tiny_rodataset_roots, use_group
    ):
        from robo_orchard_lab.dataset.robot.dataset import (
            RODataset,
            RODatasetItem,
            RODatasetItemGroup,
        )

        root = tiny_rodataset_roots[0]
        closed = []
        close = RODataset.close

        def track_close(reader):
            closed.append(weakref.ref(reader))
            close(reader)

        monkeypatch.setattr(RODataset, "close", track_close)
        cache = tmp_path / "offload"
        keys = []
        for offset in (0, 10):
            item = RODatasetItem(
                dataset_path=root,
                transform=lambda row, shift=offset: {
                    "value": row["value"] + shift
                },
            )
            keys.append(item.get_index_cache_key())
            if use_group:
                item = RODatasetItemGroup(
                    dataset_path=str(tmp_path / "source-*"),
                    transform=item.transform,
                )
            dataset = DictIterableDataset(
                [item], offload_num_batches=1, offload_dir=str(cache)
            )
            if use_group:
                assert all(
                    leaf.transform is item.transform
                    for leaf in dataset.dataset_items
                )
            values = [row["value"] for row in dataset]
            assert sorted(values) == sorted(
                list(range(offset, offset + 5)) * (2 if use_group else 1)
            )
        assert len(closed) == (20 if use_group else 10)
        assert keys[0] == keys[1]
        gc.collect()
        assert all(ref() is None for ref in closed)
        assert len(list(cache.glob("*/base/*.arrow"))) == (
            2 if use_group else 1
        )

    @pytest.mark.parametrize("worker_context", ["fork", "spawn"])
    @pytest.mark.parametrize("prepared", [False, True])
    def test_group_keeps_shared_callable_across_worker_epochs(
        self, tmp_path, tiny_rodataset_roots, worker_context, prepared
    ):
        if worker_context not in mp.get_all_start_methods():
            pytest.skip(f"{worker_context} is unavailable")
        from robo_orchard_lab.dataset.robot.dataset import RODatasetItemGroup

        owner = _ProcessIdentityTransform()
        group = RODatasetItemGroup(
            name="sim/source",
            dataset_path=str(tmp_path / "source-*"),
            transform=owner,
        )
        mixture = DictIterableDataset(
            [group],
            shuffle=True,
            seed=17,
            resample_ratios={"sim/*": 1.0},
            max_dataset_concurrency=2,
            offload_num_batches=1,
            offload_dir=str(tmp_path / "offload"),
        )
        assert [
            leaf.dataset_path for leaf in mixture.dataset_items
        ] == tiny_rodataset_roots
        restored = pickle.loads(pickle.dumps(mixture))
        assert all(
            leaf.transform is restored.logical_dataset_items[0].transform
            for leaf in restored.dataset_items
        )
        loader = DataLoader(
            mixture,
            batch_size=2,
            num_workers=2,
            multiprocessing_context=worker_context,
            persistent_workers=False,
        )
        assert all(
            leaf.transform is owner for leaf in loader.dataset.dataset_items
        )
        if prepared:
            loader = prepare_data_loader(
                loader,
                device=torch.device("cpu"),
                num_processes=1,
                process_index=0,
                put_on_device=False,
                dispatch_batches=False,
            )
        loader_iter = None
        try:
            for epoch in range(2):
                if prepared:
                    loader.set_epoch(epoch)
                else:
                    loader.dataset.set_epoch(epoch)
                values = []
                calls_by_pid = {}
                owner_ids_by_pid = {}
                loader_iter = iter(loader)
                for batch in loader_iter:
                    values.extend(batch["value"].tolist())
                    for pid, owner_id, call in zip(
                        batch["pid"].tolist(),
                        batch["owner_id"].tolist(),
                        batch["call"].tolist(),
                        strict=True,
                    ):
                        calls_by_pid.setdefault(pid, []).append(call)
                        owner_ids_by_pid.setdefault(pid, set()).add(owner_id)
                assert sorted(values) == sorted(list(range(5)) * 2)
                assert len(calls_by_pid) == 2
                assert all(len(ids) == 1 for ids in owner_ids_by_pid.values())
                assert all(
                    sorted(calls) == list(range(1, len(calls) + 1))
                    for calls in calls_by_pid.values()
                )
        finally:
            close_dataloader_resources(
                loader,
                loader_iter,
                reason=DataloaderCloseReason.TRAINER_TEARDOWN,
            )
        assert owner.calls == 0

    def test_failed_base_write_does_not_publish_and_can_retry(
        self, tmp_path, monkeypatch
    ):
        cache = tmp_path / "offload"
        dataset = DictIterableDataset(
            [TrackedItem(rows=7)],
            offload_num_batches=2,
            offload_dir=str(cache),
        )
        original = IndiceTable.save_to_file

        def failed_write(table, path, reload=False):
            Path(path).write_bytes(b"incomplete")
            raise OSError("fixture write failure")

        with monkeypatch.context() as patch:
            patch.setattr(IndiceTable, "save_to_file", failed_write)
            with pytest.raises(OSError, match="fixture write failure"):
                list(dataset)
        assert not list(cache.glob("*/base/*.arrow"))
        assert not list(cache.glob("*/base/*.tmp"))
        assert TrackedReader.live == 0
        assert IndiceTable.save_to_file is original
        assert len(list(dataset)) == 7
        assert len(list(cache.glob("*/base/*.arrow"))) == 1

    def test_exited_base_writer_releases_process_lock(self, tmp_path):
        pause = tmp_path / "pause"
        pause.touch()
        cache = tmp_path / "offload"
        item = TrackedItem(rows=7, pause_path=str(pause))
        process = mp.get_context("spawn").Process(
            target=consume_item, args=(item, str(cache)), daemon=True
        )
        process.start()
        try:
            deadline = time.monotonic() + 30
            while not Path(str(pause) + ".entered").exists():
                assert process.is_alive()
                assert time.monotonic() < deadline
                time.sleep(0.02)
            process.terminate()
            process.join(10)
            assert not process.is_alive()
            assert not list(cache.glob("*/base/*.arrow"))
        finally:
            if process.is_alive():
                process.terminate()
                process.join(10)
            pause.unlink()
        assert (
            len(
                list(
                    DictIterableDataset(
                        [item], offload_num_batches=2, offload_dir=str(cache)
                    )
                )
            )
            == 7
        )
        assert len(list(cache.glob("*/base/*.arrow"))) == 1


class TestWeightedAdmission:
    @pytest.mark.parametrize(
        "batch_size,remaining,expected",
        [
            (1, {0: 12, 1: 36, 2: 48}, [0.1, 0.3, 0.6]),
            (4, {0: 1, 1: 3, 2: 4}, [2 / 7, 2 / 7, 3 / 7]),
        ],
    )
    def test_active_weights_preserve_logical_row_shares(
        self, batch_size, remaining, expected
    ):
        view = make_sampling_view(
            targets=[12, 36, 48, 24],
            logical_indices=[0, 0, 1, 1],
            active_ids=[0, 1, 2],
            segment_remaining=remaining,
            batch_size=batch_size,
        )
        generator = SamplingProbe([0.0] * 4)
        strategy = DefaultMixtureSamplingStrategyConfig()(
            generator=generator, view=view
        )
        assert strategy.choose_active(view) == 0
        weights = generator.draws[-1]
        # Hand-derived cases include an inactive member's logical quota and
        # unequal short yields. Reader count must not multiply group weight.
        np.testing.assert_allclose(weights, expected)
        row_mass = weights * np.array(
            [min(batch_size, remaining[i]) for i in (0, 1, 2)]
        )
        np.testing.assert_allclose(
            np.array([sum(row_mass[:2]), row_mass[2]]) / row_mass.sum(),
            [0.4, 0.6],
        )
        assert not TrackedReader.events

    def test_active_weights_follow_delivered_rows_before_cursor_commit(self):
        view = make_sampling_view(
            targets=[12, 36, 48, 24],
            logical_indices=[0, 0, 1, 1],
            active_ids=[0, 1, 2],
            remaining_targets={0: 6, 1: 18, 2: 24, 3: 0},
            segment_remaining={0: 6, 1: 18, 2: 24},
        )
        generator = SamplingProbe([0.0] * 4)
        strategy = DefaultMixtureSamplingStrategyConfig()(
            generator=generator, view=view
        )
        assert strategy.choose_active(view) == 0
        np.testing.assert_allclose(generator.draws[-1], [0.125, 0.375, 0.5])

    def test_bootstrap_anchors_by_quota_then_covers_unrepresented_groups(self):
        view = make_sampling_view(
            targets=[8, 8, 16],
            logical_indices=[0, 0, 1],
            pending_ids=[0, 1, 2],
        )
        generator = SamplingProbe([])
        strategy = DefaultMixtureSamplingStrategyConfig()(
            generator=generator, view=view
        )
        assert strategy.choose_admission(view) == 0
        np.testing.assert_allclose(generator.draws[0], [0.5, 0.5])
        np.testing.assert_allclose(generator.draws[1], [0.5, 0.5])
        assert (
            strategy.choose_admission(
                replace(
                    view,
                    pending_ids=(1, 2),
                    active_ids=(0,),
                    segment_remaining=MappingProxyType({0: 8}),
                )
            )
            == 2
        )
        np.testing.assert_array_equal(generator.draws[2], [1.0])
        np.testing.assert_array_equal(generator.draws[3], [1.0])
        assert generator.random_sizes == []
        assert not TrackedReader.events

    def test_normal_admission_uses_all_live_rows_and_pending_weighted_budget(
        self,
    ):
        view = make_sampling_view(
            targets=[80, 10, 20, 90, 10],
            logical_indices=[0, 0, 0, 1, 1],
            active_ids=[0, 3],
            pending_ids=[1, 2, 4],
            remaining_targets={0: 80, 1: 10, 2: 20, 3: 10, 4: 10},
            residence_rows={1: 10, 2: 20, 4: 10},
            segment_remaining={0: 80, 3: 10},
        )
        generator = SamplingProbe([])
        strategy = DefaultMixtureSamplingStrategyConfig()(
            generator=generator, view=view
        )
        strategy.choose_active(view)
        generator.draws.clear()
        assert strategy.choose_admission(view) == 1
        # R=(110,20) includes the active rows. Bbar=(50/3,10) uses
        # pending r_i weights, giving group masses (6.6,2), then r/P.
        np.testing.assert_allclose(generator.draws[0], [33 / 43, 10 / 43])
        np.testing.assert_allclose(generator.draws[1], [1 / 3, 2 / 3])
        assert dict(view.remaining_targets) == {
            0: 80,
            1: 10,
            2: 20,
            3: 10,
            4: 10,
        }

    @pytest.mark.parametrize(
        "rows,batch_size,uniform,expected",
        [
            (10, 1, 0.0, 1),
            (10, 1, 0.5, 6),
            (10, 1, np.nextafter(1.0, 0.0), 10),
            (10, 4, 0.0, 4),
            (10, 4, 0.5, 8),
            (3, 4, 0.5, 3),
            (4, 4, 0.9, 4),
            (11, 4, 0.99, 8),
        ],
    )
    def test_initial_residency_budget_preserves_complete_yields(
        self, rows, batch_size, uniform, expected
    ):
        view = make_sampling_view(
            targets=[rows],
            logical_indices=[0],
            pending_ids=[0],
            initial_residency_slots=1,
            batch_size=batch_size,
        )
        generator = SamplingProbe([uniform])
        strategy = DefaultMixtureSamplingStrategyConfig()(
            generator=generator, view=view
        )
        assert (
            strategy.initial_residency_rows(
                0, rows=rows, batch_size=batch_size
            )
            == expected
        )
        assert generator.random_sizes == [1]
        assert not generator.draws

    @pytest.mark.parametrize("offload", [None, 2])
    @pytest.mark.parametrize(
        "batch_size,drop_last", [(None, False), (4, False), (4, True)]
    )
    def test_grouped_quotas_rebuild_for_seed_epoch_and_pickle(
        self, offload, batch_size, drop_last, tmp_path
    ):
        targets = [4, 9, 22, 0]
        dataset = DictIterableDataset(
            [
                TrackedMembers(
                    members=[
                        TrackedItem(rows=7, source=0),
                        TrackedItem(rows=18, source=1),
                    ]
                ),
                TrackedMembers(
                    members=[
                        TrackedItem(rows=11, source=2),
                        TrackedItem(rows=0, source=3),
                    ]
                ),
            ],
            shuffle=True,
            seed=17,
            resample_ratios=[0.5, 2.0],
            max_dataset_concurrency=2,
            offload_num_batches=offload,
            offload_dir=str(tmp_path),
            batch_loader_kwargs=BatchLoaderConfig(
                batch_size=batch_size, drop_last=drop_last
            )
            if batch_size
            else None,
        )

        def rows(source):
            values = list(source)
            return (
                flatten(values)
                if batch_size
                else [(row["source"], row["row"]) for row in values]
            )

        first = rows(dataset)
        assert first == rows(dataset)
        expected = {
            i: target // batch_size * batch_size if drop_last else target
            for i, target in enumerate(targets)
        }
        assert Counter(source for source, _ in first) == Counter(expected)
        dataset.set_epoch(1)
        epoch1 = rows(dataset)
        assert Counter(source for source, _ in epoch1) == Counter(expected)
        restored = pickle.loads(pickle.dumps(dataset))
        assert rows(restored) == epoch1
        dataset.set_epoch(0)
        assert rows(dataset) == first
        assert TrackedReader.high_water <= 2
        assert not list(tmp_path.glob("*/iteration-*"))

    @pytest.mark.parametrize("offload", [None, 1])
    def test_ordered_groups_keep_admission_order_without_rng(
        self, offload, tmp_path
    ):
        generator = torch.Generator().manual_seed(17)
        dataset = DictIterableDataset(
            [
                TrackedMembers(
                    members=[
                        TrackedItem(rows=3, source=0),
                        TrackedItem(rows=3, source=1),
                    ]
                ),
                TrackedItem(rows=3, source=2),
            ],
            generator=generator,
            max_dataset_concurrency=2,
            offload_num_batches=offload,
            offload_dir=str(tmp_path),
        )
        before = generator.get_state().clone()
        rows = list(dataset)
        assert [row["source"] for row in rows] == (
            [0, 1, 2] * 3 if offload else [0] * 3 + [1] * 3 + [2] * 3
        )
        assert torch.equal(generator.get_state(), before)
        assert TrackedReader.high_water <= 2

    def test_grouped_rank_worker_quotas_through_prepared_loader(
        self, tmp_path
    ):
        combined = []
        for rank in range(2):
            dataset = DictIterableDataset(
                [
                    TrackedMembers(
                        members=[
                            TrackedItem(rows=23, source=0),
                            TrackedItem(rows=11, source=1),
                        ]
                    ),
                    TrackedItem(rows=7, source=2),
                ],
                shuffle=True,
                seed=17,
                max_dataset_concurrency=2,
                offload_num_batches=1,
                offload_dir=str(tmp_path),
            ).shard(2, rank)
            raw_loader = DataLoader(
                dataset,
                batch_size=3,
                num_workers=2,
                multiprocessing_context="spawn",
                use_dataset_side_batching=True,
            )
            # The Lab loader owns exact batch counts; Accelerate replaces it
            # with a generic Torch base loader whose iterable has no __len__.
            expected_batches = len(raw_loader)
            loader = prepare_data_loader(
                raw_loader,
                device=torch.device("cpu"),
                num_processes=1,
                process_index=0,
                put_on_device=False,
                dispatch_batches=False,
            )
            iterator = iter(loader)
            try:
                batches = list(iterator)
                assert len(batches) == expected_batches
                combined.extend(flatten(batches))
            finally:
                close_dataloader_resources(
                    loader,
                    iterator,
                    reason=DataloaderCloseReason.TRAINER_TEARDOWN,
                )
        assert Counter(combined) == {
            (source, row): 1
            for source, rows in enumerate((23, 11, 7))
            for row in range(rows)
        }
        assert not list(tmp_path.glob("*/iteration-*"))

    @pytest.mark.parametrize(
        "offload,slots", [(None, 4), (1, 4), (2, 1), (2, 8)]
    )
    @pytest.mark.parametrize("drop_last", [False, True])
    @pytest.mark.parametrize("rng", ["torch", "numpy"])
    def test_full_quotas_and_short_yields(
        self, offload, drop_last, rng, slots, tmp_path
    ):
        targets = [0, 1, 2, 7, 18]

        def run():
            generator = (
                torch.Generator().manual_seed(39)
                if rng == "torch"
                else np.random.default_rng(39)
            )
            dataset = DictIterableDataset(
                [TrackedItem(rows=n, source=i) for i, n in enumerate(targets)],
                shuffle=True,
                generator=generator,
                max_dataset_concurrency=slots,
                offload_num_batches=offload,
                offload_dir=str(tmp_path),
                batch_loader_kwargs=BatchLoaderConfig(
                    batch_size=4, drop_last=drop_last
                ),
            )
            batches = list(dataset)
            sizes = {}
            for batch in batches:
                source = batch["source"].tolist()
                assert len(set(source)) == 1
                sizes.setdefault(source[0], []).append(len(source))
            return flatten(batches), sizes

        first, sizes = run()
        assert (first, sizes) == run()
        expected = {
            i: n // 4 * 4 if drop_last else n
            for i, n in enumerate(targets)
            if n >= 4 or not drop_last
        }
        assert Counter(source for source, _ in first) == Counter(expected)
        for source, target in expected.items():
            if target:
                assert Counter(sizes[source]) == Counter(
                    [4] * (target // 4) + ([target % 4] if target % 4 else [])
                )
        assert TrackedReader.high_water <= slots
        assert not list(tmp_path.glob("*/iteration-*"))

    @pytest.mark.parametrize("rng", ["torch", "numpy"])
    @pytest.mark.parametrize("rows", [[], [2, 3]], ids=["empty", "drop-zero"])
    def test_zero_output_runtime_does_not_prefetch_initial_budgets(
        self, rng, rows, tmp_path, monkeypatch
    ):
        views = []
        original = DefaultMixtureSamplingStrategy.__init__

        def observe_init(strategy, cfg, *, generator, view):
            before = (
                generator.get_state().clone()
                if rng == "torch"
                else pickle.dumps(generator.bit_generator.state)
            )
            original(strategy, cfg, generator=generator, view=view)
            views.append(view)
            if rng == "torch":
                assert torch.equal(generator.get_state(), before)
            else:
                assert pickle.dumps(generator.bit_generator.state) == before

        monkeypatch.setattr(
            DefaultMixtureSamplingStrategy, "__init__", observe_init
        )
        for offload in (None, 1):
            generator = (
                torch.Generator().manual_seed(17)
                if rng == "torch"
                else np.random.default_rng(17)
            )
            start = len(TrackedReader.events)
            dataset = DictIterableDataset(
                [TrackedItem(rows=n, source=i) for i, n in enumerate(rows)],
                shuffle=ShuffleConfig(shuffle=True, chunk_size=2),
                generator=generator,
                offload_num_batches=offload,
                offload_dir=str(tmp_path),
                batch_loader_kwargs=BatchLoaderConfig(
                    batch_size=4, drop_last=True
                ),
            )
            assert list(dataset) == []
            assert views[-1].targets == (0,) * len(rows)
            assert views[-1].initial_residency_slots == 0
            # Raw nonempty readers still initialize and finish owned cleanup;
            # their seed draws occur after the runtime-construction assertion.
            events = TrackedReader.events[start:]
            assert {
                source for kind, source, *rest in events if kind == "open"
            } == (set(range(len(rows))))
            assert {
                source for kind, source, *rest in events if kind == "close"
            } == (set(range(len(rows))))
            assert TrackedReader.live == 0
            assert not list(tmp_path.glob("*/iteration-*"))
        assert len(views) == 2

    @pytest.mark.parametrize("offload", [None, 1])
    def test_zero_output_still_validates_metadata(self, offload, tmp_path):
        class BadMetadata(TrackedItem):
            def get_dataset_row_num(self):
                return self.rows + 1

        dataset = DictIterableDataset(
            [BadMetadata(rows=2)],
            shuffle=True,
            offload_num_batches=offload,
            offload_dir=str(tmp_path),
            batch_loader_kwargs=BatchLoaderConfig(
                batch_size=8, drop_last=True
            ),
        )
        with pytest.raises(RuntimeError, match="row metadata"):
            list(dataset)
        assert TrackedReader.live == 0

    @pytest.mark.parametrize("close_after_last", [False, True])
    def test_last_yield_does_not_commit_until_resumed(
        self, close_after_last, tmp_path, monkeypatch
    ):
        from contextlib import contextmanager

        dataset = DictIterableDataset(
            [TrackedItem(rows=1)],
            shuffle=True,
            offload_num_batches=2,
            offload_dir=str(tmp_path),
        )
        original = dataset._iteration_sources
        captured = []

        @contextmanager
        def capture(context=None):
            with original(context) as sources:
                captured.append(sources[1][0])
                yield sources

        monkeypatch.setattr(dataset, "_iteration_sources", capture)
        iterator = iter(dataset)
        next(iterator)
        assert captured[0].cursor == 0
        if close_after_last:
            iterator.close()
            assert captured[0].cursor == 0
        else:
            with pytest.raises(StopIteration):
                next(iterator)
            assert captured[0].cursor == 1

    @pytest.mark.parametrize("difference", [-1, 1])
    def test_segment_output_mismatch_does_not_commit(
        self, difference, tmp_path, monkeypatch
    ):
        original = IterableWithLenDataset._prepare_torch_indices

        def wrong_count(reader, sampler):
            indices = original(reader, sampler)
            if not reader._prepared_indices:
                return indices
            if difference < 0:
                return islice(indices, len(sampler) - 1)
            return chain(indices, [99])

        monkeypatch.setattr(
            IterableWithLenDataset, "_prepare_torch_indices", wrong_count
        )
        cursor = _OffloadCursor(
            str(tmp_path), str(tmp_path / "plan.arrow"), 4, 2
        )
        iterator = cursor.iter_segment(
            TrackedItem(rows=4),
            shard_kwargs=ShardConfig(),
            shuffle=ShuffleConfig(shuffle=False),
            generator=torch.Generator().manual_seed(1),
            batch_loader_kwargs=None,
            resample_ratio=1.0,
            expected_rows=4,
        )
        with pytest.raises(RuntimeError, match="output quota"):
            list(iterator)
        assert cursor.cursor == 0

    @pytest.mark.parametrize("rng", ["torch", "numpy"])
    def test_scheduling_uses_only_explicit_rng(self, rng):
        generator = (
            torch.Generator().manual_seed(11)
            if rng == "torch"
            else np.random.default_rng(11)
        )
        torch_before = torch.get_rng_state().clone()
        numpy_before = np.random.get_state()
        view = make_sampling_view(
            targets=[1, 9],
            logical_indices=[0, 1],
            active_ids=[0, 1],
            segment_remaining={0: 1, 1: 9},
        )
        strategy = DefaultMixtureSamplingStrategyConfig()(
            generator=generator, view=view
        )
        draws = [strategy.choose_active(view) for _ in range(50)]
        assert set(draws) == {0, 1}
        assert torch.equal(torch.get_rng_state(), torch_before)
        assert all(
            np.array_equal(a, b)
            for a, b in zip(numpy_before, np.random.get_state(), strict=True)
        )

    @pytest.mark.parametrize("offload", [None, 2])
    def test_worker_targets_reuse_metadata_counts(
        self, offload, tmp_path, monkeypatch
    ):
        dataset = DictIterableDataset(
            [TrackedItem(rows=5), TrackedItem(rows=11, source=1)],
            offload_num_batches=offload,
            offload_dir=str(tmp_path),
        )
        assert dataset.total_iterator_length == 16
        monkeypatch.setattr(
            TrackedItem,
            "get_sharded_row_num",
            lambda *args, **kwargs: pytest.fail("duplicate metadata count"),
        )
        monkeypatch.setattr(
            torch.utils.data,
            "get_worker_info",
            lambda: SimpleNamespace(num_workers=2, id=1),
        )
        with dataset._iteration_sources() as (_, _, targets):
            assert targets == [2, 5]


class TestIndexResume:
    @pytest.mark.parametrize(
        ("offload", "prefetch"), [(None, True), (2, False), (2, True)]
    )
    @pytest.mark.parametrize("self_batched", [False, True])
    @pytest.mark.parametrize("drop_last", [False, True])
    def test_skipped_prefix_never_opens_payload_readers(
        self, monkeypatch, tmp_path, offload, prefetch, self_batched, drop_last
    ):
        def build():
            return DataLoader(
                DictIterableDataset(
                    [TrackedItem(rows=19, source=i) for i in range(3)],
                    shuffle=ShuffleConfig(
                        shuffle=True, chunk_size=2 if prefetch else None
                    ),
                    offload_num_batches=offload,
                    offload_dir=str(tmp_path),
                    batch_loader_kwargs=(
                        BatchLoaderConfig(batch_size=3, drop_last=drop_last)
                        if self_batched
                        else None
                    ),
                    seed=42,
                ),
                batch_size=3,
                drop_last=drop_last,
            )

        original = build()
        iterator = iter(original)
        for _ in range(4):
            next(iterator)
        snapshot = original.state_dict()
        iterator.close()
        restored = build()
        restored.load_state_dict(snapshot)
        assert restored.state_dict()["recovery"]["strategy"] == "index"
        assert restored.state_dict()["recovery"]["accuracy"] == "unknown"

        contexts = []
        create_iterator = DictIterableDataset._create_iterator
        create_reader = TrackedItem._create_dataset

        def observe_context(dataset, context):
            contexts.append(context)
            return create_iterator(dataset, context)

        def guarded_reader(item):
            assert contexts[-1].remaining == 0
            return create_reader(item)

        monkeypatch.setattr(
            DictIterableDataset, "_create_iterator", observe_context
        )
        monkeypatch.setattr(TrackedItem, "_create_dataset", guarded_reader)
        remainder = list(restored)
        assert len(remainder) == len(original) - 4
        assert restored.state_dict()["delivered_batches"] == len(original)
        assert contexts[0].remaining == 0
        assert TrackedReader.live == 0

    @pytest.mark.parametrize("offload", [None, 2])
    def test_selected_shard_and_partial_segment_restart(
        self, tmp_path, offload
    ):
        anchors = [19, 2, 17, 4, 15, 6, 13, 8, 11, 0, 9, 12]
        IndiceTable(anchors).save_to_file(str(tmp_path / "selection.arrow"))

        def build():
            return DataLoader(
                DictIterableDataset(
                    [
                        TrackedItem(
                            rows=20,
                            root=str(tmp_path),
                            split="selection",
                            num_shards=2,
                            shard_id=1,
                        )
                    ],
                    offload_num_batches=offload,
                    offload_dir=str(tmp_path),
                ),
                batch_size=1,
            )

        original = build()
        expected = [b["row"].item() for b in original]
        iterator = iter(original)
        for _ in range(3):
            next(iterator)
        snapshot = original.state_dict()
        iterator.close()
        restored = build()
        restored.load_state_dict(snapshot)
        iterator = iter(restored)
        assert next(iterator)["row"].item() == expected[3]
        snapshot2 = restored.state_dict()
        iterator.close()
        final = build()
        final.load_state_dict(snapshot2)
        assert [b["row"].item() for b in final] == expected[4:]
        assert TrackedReader.live == 0
        if offload is not None:
            for loader in (restored, final):
                assert loader.dataset.dataset_items[0]._selection_cache is None

    @pytest.mark.parametrize("skip_all", [False, True])
    def test_fully_skipped_sources_stay_closed(
        self, monkeypatch, tmp_path, skip_all
    ):
        def build():
            return DataLoader(
                DictIterableDataset(
                    [
                        TrackedItem(rows=2 if i == 0 else 6, source=i)
                        for i in range(3)
                    ],
                    offload_num_batches=2,
                    offload_dir=str(tmp_path),
                    max_dataset_concurrency=1,
                ),
                batch_size=1,
            )

        expected = [batch["source"].item() for batch in build()]
        original = build()
        iterator = iter(original)
        skipped = len(expected) if skip_all else 8
        for _ in range(skipped):
            next(iterator)
        snapshot = original.state_dict()
        iterator.close()
        create_reader = TrackedItem._create_dataset

        def guarded_reader(item):
            assert not skip_all
            assert item.source != 0
            return create_reader(item)

        monkeypatch.setattr(TrackedItem, "_create_dataset", guarded_reader)
        restored = build()
        restored.load_state_dict(snapshot)
        assert [b["source"].item() for b in restored] == expected[skipped:]
        assert TrackedReader.live == 0

    @pytest.mark.parametrize("offload", [None, 2])
    @pytest.mark.parametrize("prefetch", [False, True])
    @pytest.mark.parametrize("failure", [False, True])
    def test_interrupted_index_suffix_closes_readers_and_threads(
        self, monkeypatch, tmp_path, offload, prefetch, failure
    ):
        from robo_orchard_lab.dataset.robot import dataset_ex

        def build():
            return DataLoader(
                DictIterableDataset(
                    [TrackedItem(rows=128)],
                    seed=42,
                    offload_num_batches=offload,
                    offload_dir=str(tmp_path),
                    shuffle=ShuffleConfig(
                        shuffle=True, chunk_size=2 if prefetch else None
                    ),
                ),
                batch_size=1,
            )

        original = build()
        iterator = iter(original)
        next(iterator)
        snapshot = original.state_dict()
        iterator.close()
        prefetchers = []
        create_prefetch = dataset_ex.create_prefetch_iterator

        def track_prefetch(*args, **kwargs):
            iterator = create_prefetch(*args, **kwargs)
            prefetchers.append(iterator)
            return iterator

        monkeypatch.setattr(
            dataset_ex, "create_prefetch_iterator", track_prefetch
        )
        if failure:

            def fail_read(reader, index):
                raise RuntimeError("index suffix failure")

            monkeypatch.setattr(TrackedReader, "__getitem__", fail_read)
        restored = build()
        restored.load_state_dict(snapshot)
        iterator = iter(restored)
        try:
            if failure:
                with pytest.raises(RuntimeError, match="index suffix failure"):
                    next(iterator)
            else:
                next(iterator)
        finally:
            iterator.close()
        assert TrackedReader.live == 0
        for iterator in prefetchers:
            thread = iterator._producer_thread
            assert thread is None or not thread.is_alive()

    def test_reopened_index_suffix_reuses_offload_base_cache(
        self, monkeypatch, tmp_path
    ):
        anchors = [19, 2, 17, 4, 15, 6, 13, 8, 11, 0, 9, 12]
        IndiceTable(anchors).save_to_file(str(tmp_path / "selection.arrow"))

        def build():
            return DataLoader(
                DictIterableDataset(
                    [
                        TrackedItem(
                            rows=20, root=str(tmp_path), split="selection"
                        )
                    ],
                    offload_num_batches=2,
                    offload_dir=str(tmp_path),
                ),
                batch_size=1,
            )

        original = build()
        iterator = iter(original)
        next(iterator)
        state = original.state_dict()
        iterator.close()

        def rebuild_forbidden(item, shard_config):
            raise AssertionError("offload base should already be cached")

        monkeypatch.setattr(TrackedItem, "create_dataset", rebuild_forbidden)
        restored = build()
        restored.load_state_dict(state)
        assert [batch["row"].item() for batch in restored] == anchors[1:]
        assert TrackedReader.live == 0
