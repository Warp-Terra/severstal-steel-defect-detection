"""
Class-aware sampler regression tests.
"""

import numpy as np
import pandas as pd
import tempfile
from pathlib import Path
from torch.utils.data import WeightedRandomSampler


def make_split_df():
    return pd.DataFrame(
        [
            {"ImageId": "img_c1.jpg", "ClassId": 1, "EncodedPixels": "1 2"},
            {"ImageId": "img_c2.jpg", "ClassId": 2, "EncodedPixels": "3 4"},
            {"ImageId": "img_c14.jpg", "ClassId": 1, "EncodedPixels": "5 6"},
            {"ImageId": "img_c14.jpg", "ClassId": 4, "EncodedPixels": "7 8"},
            {"ImageId": "img_c3.jpg", "ClassId": 3, "EncodedPixels": "9 10"},
            {"ImageId": "img_neg.jpg", "ClassId": 1, "EncodedPixels": np.nan},
        ]
    )


def test_dataset_build_sample_weights_uses_class_presence_max_rule():
    from src.data.dataset import SteelDataset

    dataset = SteelDataset(
        df=make_split_df(),
        images_dir="unused_images_dir",
        transforms=None,
        phase="train",
    )

    weights = dataset.build_sample_weights(
        class_weights=[1.5, 3.0, 1.0, 1.5],
        default_weight=1.0,
        mode="max",
    )

    assert weights.tolist() == [1.5, 3.0, 1.5, 1.0, 1.0]


def test_create_class_aware_sampler_returns_weighted_random_sampler():
    from src.data.dataset import SteelDataset
    from src.data.sampler import create_class_aware_sampler

    dataset = SteelDataset(
        df=make_split_df(),
        images_dir="unused_images_dir",
        transforms=None,
        phase="train",
    )

    sampler, sample_weights = create_class_aware_sampler(
        dataset=dataset,
        class_weights=[1.5, 3.0, 1.0, 1.5],
        default_weight=1.0,
        mode="max",
        replacement=True,
    )

    assert isinstance(sampler, WeightedRandomSampler)
    assert sampler.replacement is True
    assert sampler.num_samples == len(dataset)
    assert sample_weights.tolist() == [1.5, 3.0, 1.5, 1.0, 1.0]


def test_train_unetpp_create_dataloaders_uses_class_aware_sampler():
    from src.training.train_unetpp import create_dataloaders

    split_df = make_split_df()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        train_csv = tmpdir_path / "train_split.csv"
        val_csv = tmpdir_path / "val_split.csv"
        split_df.to_csv(train_csv, index=False)
        split_df.to_csv(val_csv, index=False)

        config = {
            "training": {
                "batch_size": 2,
            },
            "data": {
                "train_split": str(train_csv),
                "val_split": str(val_csv),
                "train_images_dir": "unused_images_dir",
                "num_workers": 0,
                "pin_memory": False,
                "sampler": {
                    "type": "class_aware",
                    "default_weight": 1.0,
                    "class_weights": [1.5, 3.0, 1.0, 1.5],
                    "mode": "max",
                    "replacement": True,
                },
            },
        }

        train_loader, val_loader = create_dataloaders(config)

        assert isinstance(train_loader.sampler, WeightedRandomSampler)
        assert train_loader.sampler.num_samples == len(train_loader.dataset)
        assert not isinstance(val_loader.sampler, WeightedRandomSampler)
