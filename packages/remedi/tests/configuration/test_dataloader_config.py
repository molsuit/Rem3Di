"""``DataLoaderConfig.build``: both sampling kinds follow the seed, and the
validation loaders may drop the persistent workers."""

from __future__ import annotations

import numpy as np
import pytest
from torch.utils.data import Dataset

from remedi.configuration.dataloader_config import (
    BucketBatchSamplingConfig,
    DataLoaderConfig,
    RandomShuffleSamplingConfig,
)


class _Indices(Dataset):
    def __init__(self, length: int) -> None:
        self.length = length

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> int:
        return index


def _config(
    workers: int,
    sampling: BucketBatchSamplingConfig
    | RandomShuffleSamplingConfig = BucketBatchSamplingConfig(max_atoms_per_batch=40),
) -> DataLoaderConfig:
    return DataLoaderConfig(
        batch_sampling=sampling, num_workers=workers, pin_memory=False
    )


@pytest.mark.parametrize(
    "sampling",
    [
        BucketBatchSamplingConfig(max_atoms_per_batch=40),
        RandomShuffleSamplingConfig(batch_size=5),
    ],
    ids=["bucket_batch", "random_shuffle"],
)
def test_batches_follow_the_seed(
    sampling: BucketBatchSamplingConfig | RandomShuffleSamplingConfig,
) -> None:
    config = _config(workers=0, sampling=sampling)
    lengths = np.full(200, 8)

    def batches(seed: int) -> list[list[int]]:
        loader = config.build(
            _Indices(200), lengths=lengths, collate_fn=list, seed=seed
        )
        return list(loader)

    first = batches(1)
    assert sorted(index for batch in first for index in batch) == list(range(200))
    assert first == batches(1)
    assert first != batches(2)


def test_bucket_batches_need_the_lengths() -> None:
    with pytest.raises(ValueError, match="lengths"):
        _config(workers=0).build(_Indices(10), collate_fn=list)


def test_validation_loaders_can_drop_persistent_workers() -> None:
    config = _config(workers=1)
    lengths = np.full(10, 8)
    training = config.build(_Indices(10), lengths=lengths, collate_fn=list)
    validation = config.build(
        _Indices(10), lengths=lengths, collate_fn=list, persistent_workers=False
    )
    assert training.persistent_workers
    assert not validation.persistent_workers
