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
from __future__ import annotations
import os
from abc import ABCMeta, abstractmethod
from itertools import chain, islice
from typing import (
    Any,
    Iterable,
    Iterator,
    Literal,
    Protocol,
    runtime_checkable,
)

import numpy as np
import pyarrow as pa
import torch
from datasets.arrow_dataset import InMemoryTable, MemoryMappedTable, Table
from datasets.formatting import query_table
from datasets.table import concat_tables
from torch.utils.data.sampler import Sampler
from typing_extensions import Self, TypeAlias

__all__ = [
    "IndiceTable",
    "ChunkedIndiceTable",
    "IndiceTableSampler",
    "DEFAULT_SAMPLING_SEED",
]

DEFAULT_SAMPLING_SEED = 42
"""Default seed for framework-owned dataset sampling streams."""


@runtime_checkable
class Sized(Protocol):
    """A protocol for object that have a length."""

    def __len__(self) -> int: ...


ShardStrategy: TypeAlias = Literal["drop_last", "pad_last"] | None


@runtime_checkable
class AccessibleByIndex(Protocol):
    """A protocol for object that can be accessed by index."""

    def __getitem__(self, index: int) -> int: ...


class TableMixin(metaclass=ABCMeta):
    @abstractmethod
    def take(self, key: int | slice | range | Iterator[int]): ...

    @abstractmethod
    def shuffle(
        self, generator: torch.Generator | np.random.Generator | None = None
    ):
        """Shuffle the indices and return a new table.

        After shuffling, the order of the indices will be changed, but the
        set of indices will remain the same.

        When ``generator`` is None, implementations derive a temporary
        generator from the current process's default Torch RNG. PyTorch seeds
        that default RNG separately in each DataLoader worker, which avoids
        replaying an identical explicit-generator state copied from the parent
        process by ``fork``. Creating the temporary generator is intentional;
        its cost is normally dominated by permutation and table
        materialization. Callers that pass an explicit generator remain
        responsible for making its state process-local when using workers.

        Args:
            generator (torch.Generator | np.random.Generator | None, optional):
                Generator used in shuffling. If None, a new generator will be
                created with a random seed. Default: None.
        """
        ...

    @abstractmethod
    def to_pylist(self) -> list: ...

    @abstractmethod
    def to_numpy(self) -> np.ndarray: ...

    @abstractmethod
    def __len__(self) -> int: ...

    @abstractmethod
    def __iter__(self): ...

    @abstractmethod
    def __getitem__(self, index: int) -> int: ...

    @abstractmethod
    def shard(
        self,
        num_shards: int,
        shard_id: int,
        contiguous: bool = True,
        shard_strategy: ShardStrategy = None,
    ):
        """Shard the indices into num_shards shards.

        Args:
            num_shards (int): Number of shards to divide the dataset into.
            shard_id (int): Index of the current shard.
            contiguous (bool, optional): If True, then the dataset will
                be split into contiguous chunks. If False, then the dataset
                will be split into non-contiguous chunks. Default: True.
            shard_strategy (ShardStrategy, optional): Strategy to handle
                the last few indices if the dataset size is not
                divisible by num_shards. Options are "drop_last" to drop the last
                few indices or "pad_last" to pad the last few indices with the
                beginning indices. If None, then no special handling will be done and
                the last shard may have fewer indices than the others. Default: None.
        """  # noqa: E501
        ...


def _shuffle_generator(
    generator: torch.Generator | np.random.Generator | None,
) -> torch.Generator | np.random.Generator:
    """Derive one worker-local stream per shuffle when none is supplied."""
    if generator is not None:
        return generator
    seed = int(torch.empty((), dtype=torch.int64).random_().item())
    return torch.Generator().manual_seed(seed)


def _permutation(
    size: int, generator: torch.Generator | np.random.Generator
) -> np.ndarray:
    if isinstance(generator, torch.Generator):
        return torch.randperm(size, generator=generator).numpy()
    return generator.permutation(size)


class IndiceTable(TableMixin):
    """Class that use pyarrow Table to store indices.

    Args:
        indices (Table | list[int] | str | torch.Tensor | np.ndarray): The
            indices to sample from. It can be a pyarrow Table with one column
            of type uint64, a list of integers, a numpy array of integers,
            a torch tensor of integers, or a string representing the path to
            a pyarrow Table file.

    """

    def __init__(
        self,
        indices: (
            Table
            | list[int]
            | str
            | torch.Tensor
            | np.ndarray
            | int
            | pa.Table
        ),
    ):
        if isinstance(indices, Table):
            self.table = indices
        elif isinstance(indices, pa.Table):
            self.table = Table(indices)
        elif isinstance(indices, int):
            self.table = self._list2memtable(
                np.arange(indices, dtype=np.int64)
            )
        elif isinstance(indices, (list, np.ndarray, torch.Tensor)):
            self.table = self._list2memtable(indices)
        elif isinstance(indices, str):
            self.table = self._table_from_file(indices)
        else:
            raise TypeError(
                f"indices must be of type Table, list[int], or str, "
                f"but got {type(indices)}"
            )
        if self.table.num_columns != 1:
            raise ValueError(
                f"indices table must have exactly one column, "
                f"but got {self.table.num_columns}"
            )
        if self.table.column(0).type not in [pa.uint64(), pa.int64()]:
            raise ValueError(
                f"indices table column must be of type uint64 or int64, "
                f"but got {self.table.column(0).type}"
            )

    def _list2memtable(
        self, indices: list[int] | np.ndarray | torch.Tensor
    ) -> InMemoryTable:
        if isinstance(indices, torch.Tensor):
            indices = indices.numpy()
        if isinstance(indices, np.ndarray):
            indice_arr = pa.array(indices)
        else:
            indice_arr = pa.array(indices, type=pa.uint64())
        return InMemoryTable.from_arrays([indice_arr], names=["indices"])

    def _table_from_file(self, filepath: str) -> MemoryMappedTable:
        return MemoryMappedTable.from_file(filepath)

    def __getitem__(self, index: Any) -> Any:
        return self.table.column(0)[index].as_py()

    def __len__(self) -> int:
        return self.table.num_rows

    def __iter__(self) -> Iterator[int]:
        for i in range(len(self)):
            yield self[i]

    def take(self, key: int | slice | range | Iterator[int]) -> IndiceTable:
        """Return a new IndiceTable with the rows specified by key."""
        return IndiceTable(query_table(self.table, key))

    def save_to_file(self, filepath: str, reload: bool = False) -> None:
        """Save this table as a native Arrow stream, preserving its schema.

        Existing Arrow batches are written directly, retaining their integer
        type, field names and metadata. With ``reload=True``, replace this
        table with a memory-mapped view of the completed file; otherwise the
        current table stays unchanged.

        Use :meth:`save_index_stream` for an iterable that has not been
        materialized as a table. Both methods write files readable by
        ``IndiceTable(filepath)``. The caller owns publication and removal;
        a failed write may leave an incomplete file.
        """
        self._save_batches_to_file(
            filepath, self.table.schema, self.table.to_batches()
        )
        if reload:
            self.table = self._table_from_file(filepath)

    @staticmethod
    def save_index_stream(filepath: str, indices: Iterable[int]) -> int:
        """Save a finite index iterable without materializing the full table.

        Consume the iterable once in batches of up to 16 MiB of signed int64
        indices, preserving order and duplicates. The native Arrow stream
        has one ``indices`` column, readable by ``IndiceTable(filepath)``.
        Use :meth:`save_to_file` to preserve an existing table's schema or to
        reload that table after saving.

        The caller owns publication and removal; an iteration or write failure
        propagates and may leave an incomplete file that must not be published.

        Args:
            filepath (str): Destination file, overwritten if it exists.
            indices (Iterable[int]): Finite indices convertible to int64.

        Returns:
            int: Number of rows in the successfully completed file.
        """
        schema = pa.schema([("indices", pa.int64())])
        source = (int(index) for index in indices)

        def batches() -> Iterator[pa.RecordBatch]:
            batch_rows = 2_097_152  # 16 MiB of int64 row indices.
            while True:
                rows = np.fromiter(islice(source, batch_rows), dtype=np.int64)
                if not rows.size:
                    return
                yield pa.record_batch([rows], schema=schema)

        return IndiceTable._save_batches_to_file(filepath, schema, batches())

    @staticmethod
    def _save_batches_to_file(
        filepath: str,
        schema: pa.Schema,
        batches: Iterable[pa.RecordBatch],
    ) -> int:
        """Write both table and iterable batches through one Arrow boundary."""
        count = 0
        with pa.RecordBatchStreamWriter(filepath, schema) as writer:
            for batch in batches:
                writer.write_batch(batch)
                count += batch.num_rows
        return count

    def shuffle(
        self, generator: torch.Generator | np.random.Generator | None = None
    ) -> IndiceTable:
        order = _permutation(len(self), _shuffle_generator(generator))
        return IndiceTable(self.to_numpy()[order])

    def to_pylist(self) -> list[int]:
        return self.table.column(0).to_pylist()

    def to_numpy(self) -> np.ndarray:
        return self.table.column(0).to_numpy()

    @property
    def indice_source(self) -> str:
        """Return the source of the indices, either "memory" or "file"."""
        if isinstance(self.table, InMemoryTable):
            return "memory"
        elif isinstance(self.table, MemoryMappedTable):
            return "file://" + os.path.abspath(self.table.path)
        else:
            raise TypeError(
                f"Unsupported table type: {type(self.table)}. "
                f"Expected InMemoryTable or MemoryMappedTable."
            )

    def shard(
        self,
        num_shards: int,
        shard_id: int,
        contiguous: bool = True,
        shard_strategy: ShardStrategy = None,
    ) -> IndiceTable:
        if not 0 <= shard_id < num_shards:
            raise ValueError("shard_id should be in [0, num_shards-1]")

        if shard_strategy == "drop_last":
            table_for_shard = self._prepare_table_shard_even_drop_last(
                num_shards
            )
        elif shard_strategy == "pad_last":
            table_for_shard = self._prepare_table_shard_even_pad_last(
                num_shards
            )
        else:
            table_for_shard = self.table

        return IndiceTable(
            InMemoryTable(
                _shard_table(
                    table_for_shard,
                    num_shards=num_shards,
                    shard_id=shard_id,
                    contiguous=contiguous,
                )
            )
        )

    def _prepare_table_shard_even_drop_last(self, num_shards: int) -> Table:
        dataset_len = len(self)
        drop_num = dataset_len % num_shards
        if drop_num >= dataset_len:
            raise ValueError(
                "IndiceTable has fewer rows than num_shards, cannot "
                "shard by dropping last few indices."
            )
        table_for_shard = (
            Table(query_table(self.table, slice(0, dataset_len - drop_num)))
            if drop_num > 0
            else self.table
        )
        return table_for_shard

    def _prepare_table_shard_even_pad_last(self, num_shards: int) -> Table:
        dataset_len = len(self)
        if dataset_len == 0:
            raise ValueError(
                "Cannot shard an empty indice table when using "
                "pad_last strategy."
            )
        pad_num = (num_shards - dataset_len % num_shards) % num_shards
        if pad_num > 0:
            to_pad = [self[i % dataset_len] for i in range(pad_num)]
            to_pad_table = InMemoryTable.from_arrays(
                [pa.array(to_pad, type=self.table.column(0).type)],
                names=["indices"],
            )
            return concat_tables([self.table, to_pad_table])
        else:
            return self.table

    def __repr__(self) -> str:
        return (
            f"IndiceTable(num_rows={len(self)}, source={self.indice_source})"
        )


def _gather_rows(
    arrays: list[np.ndarray], ends: np.ndarray, indices: np.ndarray
) -> np.ndarray:
    """Gather a batch without concatenating a fragmented Arrow column."""
    if len(arrays) == 1:
        return arrays[0][indices]
    flat = indices.ravel()
    source = ends.searchsorted(flat, side="right")
    order = source.argsort(kind="stable")
    rows = np.empty(flat.size, dtype=arrays[0].dtype)
    # Each group indexes one Arrow buffer. Scatter back to shuffle order.
    for group in np.split(order, np.flatnonzero(np.diff(source[order])) + 1):
        i = source[group[0]]
        start = ends[i - 1] if i else 0
        rows[group] = arrays[i][flat[group] - start]
    return rows.reshape(indices.shape)


class ChunkedIndiceTable(TableMixin):
    """Group row indices into chunks for locality-preserving shuffle.

    Flat input tracks only the position of a short chunk. Accessing ``chunks``
    materializes and caches the individual views. Treat them as read-only.
    Prebuilt chunks and chunks returned by a custom table's ``take`` use
    their own ``shuffle`` methods. Subclasses of this class retain their
    type through sharding, selection and shuffle. A custom constructor
    must accept both input forms. Shuffle passes prebuilt chunks to it
    so the final boundaries are visible during initialization. An empty
    flat table stays flat.

    Args:
        indice_table: A flat index table or a list of prebuilt chunks.
        chunk_size: Nominal width for flat input, clamped to at least two
            rows when possible. Use None for prebuilt chunks.
    """

    def __init__(
        self,
        indice_table: IndiceTable | list[IndiceTable],
        chunk_size: int | None,
    ) -> None:
        self._chunks: list[IndiceTable] | None = None
        self._short_chunk: int | None = None
        self._chunk_ends: np.ndarray | None = None
        # Custom constructors must see final boundaries during initialization.
        # Prebuilt or custom index tables can define their own permutations.
        self._shuffle_flat = (
            type(indice_table) is IndiceTable
            and type(self).__init__ is ChunkedIndiceTable.__init__
        )
        if isinstance(indice_table, IndiceTable) and chunk_size is not None:
            size = len(indice_table)
            # Keep the existing unsigned dtype for empty flat tables.
            self._full_table = indice_table if size else IndiceTable([])
            self._chunk_size = min(max(chunk_size, 2), size)
            if size and size % self._chunk_size:
                self._short_chunk = size // self._chunk_size
        elif isinstance(indice_table, list) and chunk_size is None:
            self._chunks = indice_table
            self._full_table = IndiceTable(
                concat_tables([chunk.table for chunk in indice_table])
            )
            # A short chunk can move to the front. Retain the convention
            # of inferring the nominal width from the first two chunks.
            self._chunk_size = max(map(len, indice_table[:2]))
        else:
            raise ValueError(
                "If indice_table is an IndiceTable, chunk_size must "
                "be provided. "
                "If indice_table is a list of IndiceTable, "
                "chunk_size must be None."
            )

    @property
    def chunks(self) -> list[IndiceTable]:
        """Return the chunks in their current order, including a short tail."""
        if self._chunks is None:
            chunks = []
            start = 0
            while start < len(self):
                width = self._chunk_size
                if len(chunks) == self._short_chunk:
                    width = len(self) % width
                chunks.append(
                    self._full_table.take(slice(start, start + width))
                )
                start += width
            self._chunks = chunks
        return self._chunks

    def __getitem__(self, index: int) -> int:
        if self._shuffle_flat:
            return self._full_table[index]
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError("Index out of range")
        if self._chunk_ends is None:
            self._chunk_ends = np.cumsum([len(c) for c in self.chunks])
        pos = int(self._chunk_ends.searchsorted(index, side="right"))
        start = int(self._chunk_ends[pos - 1]) if pos else 0
        return self.chunks[pos][index - start]

    @property
    def chunk_size(self) -> int:
        """Return the nominal width used when selecting or sharding rows."""
        return self._chunk_size

    def _shuffled_batches(
        self,
        generator: torch.Generator | np.random.Generator,
    ) -> Iterator[np.ndarray]:
        """Yield flat rows in output order, keeping each chunk intact.

        Draw the order and a private row seed up front. Consuming a prefix
        then advances the caller's stream as far as a complete shuffle.
        A short chunk is yielded separately, even after it moves.
        """
        width = self._chunk_size
        if not width:
            return
        count, tail = divmod(len(self), width)
        order = _permutation(count + bool(tail), generator)
        if isinstance(generator, torch.Generator):
            seed = torch.empty((), dtype=torch.int64).random_(
                generator=generator
            )
        else:
            seed = generator.integers(np.iinfo(np.int64).max)
        rng = np.random.default_rng(int(seed))

        column = self._full_table.table.column(0)
        arrays = [chunk.to_numpy() for chunk in column.chunks]
        ends = np.cumsum([len(a) for a in arrays])
        short = self._short_chunk
        runs: tuple[np.ndarray, ...] = (order,)
        if short is not None:
            pos = int(np.argmax(order == short))
            runs = (order[:pos], order[pos + 1 :])

        # Bound the gather and row buffer to 65536 rows or one wider chunk.
        step = max(1, 65536 // width)
        offsets = np.arange(width)
        for run_index, run in enumerate(runs):
            if run_index and short is not None:
                start = short * width
                yield rng.permutation(column.slice(start, tail).to_numpy())
            for i in range(0, len(run), step):
                ids = run[i : i + step]
                starts = ids * width
                if short is not None and short < count:
                    starts -= (ids > short) * (width - tail)
                rows = _gather_rows(arrays, ends, starts[:, None] + offsets)
                rng.permuted(rows, axis=1, out=rows)
                yield rows.ravel()

    def shuffle(
        self, generator: torch.Generator | np.random.Generator | None = None
    ) -> Self:
        """Materialize the same chunk and row order used by the sampler."""
        generator = _shuffle_generator(generator)
        if not self._shuffle_flat and (chunks := self.chunks):
            order = _permutation(len(chunks), generator)
            shuffled_chunks = [c.shuffle(generator=generator) for c in chunks]
            return type(self)(
                indice_table=[shuffled_chunks[i] for i in order],
                chunk_size=None,
            )

        dtype = self._full_table.table.column(0).type.to_pandas_dtype()
        shuffled = np.empty(len(self), dtype=dtype)
        start = 0
        short = None
        for rows in self._shuffled_batches(generator):
            if len(rows) < self._chunk_size:
                short = start // self._chunk_size
            shuffled[start : start + len(rows)] = rows
            start += len(rows)
        result = type(self)(
            indice_table=IndiceTable(shuffled), chunk_size=self._chunk_size
        )
        result._short_chunk = short
        return result

    def take(self, key: int | slice | range | Iterator[int]) -> Self:
        """Return a new ChunkedIndiceTable with the rows specified by key."""

        return type(self)(
            indice_table=self._full_table.take(key),
            chunk_size=self.chunk_size,
        )

    def to_pylist(self) -> list[int]:
        return self._full_table.to_pylist()

    def to_numpy(self) -> np.ndarray:
        return self._full_table.to_numpy()

    def __len__(self) -> int:
        return len(self._full_table)

    def __iter__(self) -> Iterator[int]:
        if self._shuffle_flat:
            return map(int, self.to_numpy())
        return chain.from_iterable(self.chunks)

    def shard(
        self,
        num_shards: int,
        shard_id: int,
        contiguous: bool = True,
        shard_strategy: ShardStrategy = None,
    ) -> Self:
        if contiguous is False:
            raise TypeError(
                "Non-contiguous sharding is not supported for "
                "ChunkedIndiceTable"
            )
        return type(self)(
            indice_table=self._full_table.shard(
                num_shards=num_shards,
                shard_id=shard_id,
                contiguous=contiguous,
                shard_strategy=shard_strategy,
            ),
            chunk_size=self.chunk_size,
        )


class IndiceTableSampler(Sampler[int]):
    """Sampler that samples elements from a given list of indices.

    Iteration streams shuffled flat chunks in bounded batches. It stores
    the full chunk order and gathers rows from the original Arrow batches.
    Explicit ``shuffle_indices()`` replaces the stored table instead.

    Args:
        indices (Table | list[int] | str | torch.Tensor | np.ndarray): The
            indices to sample from. It can be a pyarrow Table with one column
            of type uint64, a list of integers, a numpy array of integers,
            a torch tensor of integers, or a string representing the path to
            a pyarrow Table file.
        shuffle_chunk_size (int, optional): The size of each chunk for shuffle.
            If provided, the indices will be split into chunks of the given
            size. If None, then no chunking will be done and the indices will
            be treated as a single chunk. Default: None.
        shuffle (bool, optional): If True, then the indices will be shuffled
            before being returned. Default: False.
        generator (torch.Generator | np.random.Generator, optional): RNG.
            Default: None.

    """

    def __init__(
        self,
        indices: (
            Table
            | list[int]
            | str
            | torch.Tensor
            | np.ndarray
            | int
            | IndiceTable
            | ChunkedIndiceTable
        ),
        shuffle: bool = False,
        shuffle_chunk_size: int | None = None,
        generator: torch.Generator | np.random.Generator | None = None,
    ) -> None:
        self.generator = generator
        self.shuffle = shuffle
        if not isinstance(indices, TableMixin):
            self.table = IndiceTable(indices)
        else:
            self.table = indices
        if shuffle_chunk_size is not None and shuffle:
            if not isinstance(self.table, ChunkedIndiceTable):
                self.table = ChunkedIndiceTable(
                    self.table, chunk_size=shuffle_chunk_size
                )
            else:
                raise ValueError(
                    "shuffle_chunk_size should not be provided when "
                    "indices is already a ChunkedIndiceTable."
                )

    def shuffle_indices(self) -> None:
        """Shuffle the indices in place."""
        self.table = self.table.shuffle(generator=self.generator)

    def __iter__(self) -> Iterator[int]:
        table = self.table
        if not self.shuffle:
            yield from table
        elif type(table) is ChunkedIndiceTable and table._shuffle_flat:
            generator = _shuffle_generator(self.generator)
            for rows in table._shuffled_batches(generator):
                yield from rows.tolist()
        else:
            yield from table.shuffle(generator=self.generator)

    def __len__(self) -> int:
        return len(self.table)

    def take(
        self, key: int | slice | range | Iterator[int]
    ) -> IndiceTableSampler:
        """Return a new IndiceTableSampler with the rows specified by key."""
        return IndiceTableSampler(
            indices=self.table.take(key),
            shuffle=self.shuffle,
            generator=self.generator,
        )

    def shard(
        self,
        num_shards: int,
        shard_id: int,
        contiguous: bool = True,
        shard_strategy: ShardStrategy = None,
    ) -> IndiceTableSampler:
        """Shard the indices into num_shards shards.

        Args:
            num_shards (int): Number of shards to divide the dataset into.
            shard_id (int): Index of the current shard.
            contiguous (bool, optional): If True, then the dataset will
                be split into contiguous chunks. If False, then the dataset
                will be split into non-contiguous chunks. Default: True.
            shard_strategy (ShardStrategy, optional): Strategy to handle
                the last few indices if the dataset size is not divisible by
                num_shards. Options are "drop_last" to drop the last
                few indices or "pad_last" to pad the last few indices with the
                beginning indices. If None, then no special handling will be
                done and the last shard may have fewer indices than the others.
                Default: None.

        """
        new_table = self.table.shard(
            num_shards=num_shards,
            shard_id=shard_id,
            contiguous=contiguous,
            shard_strategy=shard_strategy,
        )
        return IndiceTableSampler(
            indices=new_table,
            shuffle=self.shuffle,
            generator=self.generator,
        )


def _shard_table(
    table: Table, num_shards: int, shard_id: int, contiguous: bool = True
) -> Table:
    """Shard the indices into num_shards shards.

    Args:
        num_shards (int): Number of shards to divide the dataset into.
        shard_id (int): Index of the current shard.
        contiguous (bool, optional): If True, then the dataset will
            be split into contiguous chunks. If False, then the dataset
            will be split into non-contiguous chunks. Default: True.
    """
    if not 0 <= shard_id < num_shards:
        raise ValueError("shard_id should be in [0, num_shards-1]")
    dataset_len = len(table)
    if contiguous:
        div = dataset_len // num_shards
        mod = dataset_len % num_shards
        start = div * shard_id + min(shard_id, mod)
        end = start + div + (1 if shard_id < mod else 0)
        new_table = query_table(table, slice(start, end))
    else:
        new_table = query_table(
            table,
            np.arange(shard_id, dataset_len, num_shards, dtype=np.uint64),
        )
    return new_table
