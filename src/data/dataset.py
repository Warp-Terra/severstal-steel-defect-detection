"""
钢铁缺陷数据集类
支持多类别分割任务
"""

import os
from pathlib import Path
from typing import Tuple, Optional, Callable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image

from .rle import rle_decode


class SteelDataset(Dataset):
    """
    Severstal钢铁缺陷检测数据集

    Args:
        df: 包含ImageId、ClassId、EncodedPixels的DataFrame
        images_dir: 图像目录路径
        transforms: 数据增强变换
        phase: 'train' 或 'val'
    """

    NUM_CLASSES = 4
    IMAGE_HEIGHT = 256
    IMAGE_WIDTH = 1600

    def __init__(
        self,
        df: pd.DataFrame,
        images_dir: str,
        transforms: Optional[Callable] = None,
        phase: str = 'train'
    ):
        self.df = df.copy()
        self.images_dir = Path(images_dir)
        self.transforms = transforms
        self.phase = phase

        # 构建图像到掩码的映射
        self.image_ids = self.df['ImageId'].unique()
        self.image_to_masks = self._build_mask_mapping()

    def _build_mask_mapping(self) -> dict:
        """构建图像ID到多类别掩码的映射"""
        mapping = {}
        for image_id in self.image_ids:
            image_df = self.df[self.df['ImageId'] == image_id]
            masks = np.zeros(
                (self.NUM_CLASSES, self.IMAGE_HEIGHT, self.IMAGE_WIDTH),
                dtype=np.uint8
            )
            for _, row in image_df.iterrows():
                class_id = int(row['ClassId']) - 1  # 转为0-indexed
                rle = row['EncodedPixels']
                if pd.notna(rle):
                    mask = rle_decode(rle, (self.IMAGE_HEIGHT, self.IMAGE_WIDTH))
                    masks[class_id] = mask
            mapping[image_id] = masks
        return mapping

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        获取一个样本

        Returns:
            image: 形状为 (3, H, W) 的tensor
            mask: 形状为 (NUM_CLASSES, H, W) 的tensor
        """
        image_id = self.image_ids[idx]

        # 加载图像
        image_path = self.images_dir / image_id
        image = np.array(Image.open(image_path).convert('RGB'))

        # 获取掩码 (C, H, W) -> (H, W, C) 用于albumentations
        mask = self.image_to_masks[image_id]
        mask = np.transpose(mask, (1, 2, 0))  # 转换维度

        # 应用变换
        if self.transforms:
            augmented = self.transforms(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
            # 如果mask被转换为tensor，转回numpy
            if torch.is_tensor(mask):
                mask = mask.numpy()
            # 转回 (C, H, W) 格式
            mask = np.transpose(mask, (2, 0, 1))

        # 确保是tensor格式
        if not torch.is_tensor(image):
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        if not torch.is_tensor(mask):
            mask = torch.from_numpy(mask).float()

        return image, mask

    def get_image_ids(self) -> np.ndarray:
        """获取所有图像ID"""
        return self.image_ids.copy()


def create_datasets(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    train_images_dir: str,
    val_images_dir: str,
    train_transforms: Optional[Callable] = None,
    val_transforms: Optional[Callable] = None
) -> Tuple[SteelDataset, SteelDataset]:
    """
    创建训练集和验证集

    Args:
        train_df: 训练集DataFrame
        val_df: 验证集DataFrame
        train_images_dir: 训练图像目录
        val_images_dir: 验证图像目录
        train_transforms: 训练变换
        val_transforms: 验证变换

    Returns:
        train_dataset, val_dataset
    """
    train_dataset = SteelDataset(
        df=train_df,
        images_dir=train_images_dir,
        transforms=train_transforms,
        phase='train'
    )

    val_dataset = SteelDataset(
        df=val_df,
        images_dir=val_images_dir,
        transforms=val_transforms,
        phase='val'
    )

    return train_dataset, val_dataset
