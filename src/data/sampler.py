"""
采样器辅助工具。

当前主用于 B4-v2a 的 class-aware sampler。
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch
from torch.utils.data import WeightedRandomSampler

from .dataset import SteelDataset


def create_class_aware_sampler(
    dataset: SteelDataset,
    class_weights: Sequence[float],
    default_weight: float = 1.0,
    mode: str = 'max',
    replacement: bool = True,
    num_samples: Optional[int] = None,
) -> Tuple[WeightedRandomSampler, torch.DoubleTensor]:
    """根据图像类别存在情况创建 WeightedRandomSampler。"""
    sample_weights = dataset.build_sample_weights(
        class_weights=class_weights,
        default_weight=default_weight,
        mode=mode,
    )

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=num_samples or len(sample_weights),
        replacement=replacement,
    )
    return sampler, sample_weights
