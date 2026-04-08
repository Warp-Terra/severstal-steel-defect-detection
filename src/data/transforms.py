"""
数据增强变换
针对钢铁缺陷检测任务优化
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2
from typing import Tuple


def get_training_transforms(
    image_size: Tuple[int, int] = (256, 1600),
    p_flip: float = 0.5,
    p_rotate: float = 0.3,
    p_brightness: float = 0.3,
    p_elastic: float = 0.2
) -> A.Compose:
    """
    获取训练数据增强

    Args:
        image_size: 输出图像尺寸 (H, W)
        p_flip: 翻转概率
        p_rotate: 旋转概率
        p_brightness: 亮度调整概率
        p_elastic: 弹性形变概率

    Returns:
        Albumentations Compose对象
    """
    transforms = [
        # 水平翻转 (钢板图像通常可以水平翻转)
        A.HorizontalFlip(p=p_flip),

        # 垂直翻转 (谨慎使用，某些缺陷可能有方向性)
        A.VerticalFlip(p=0.3),

        # 随机旋转 (小角度)
        A.ShiftScaleRotate(
            shift_limit=0.05,
            scale_limit=0.1,
            rotate_limit=15,
            p=p_rotate,
            border_mode=0  # 常数填充
        ),

        # 亮度/对比度调整
        A.OneOf([
            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=1.0
            ),
            A.RandomGamma(gamma_limit=(80, 120), p=1.0),
        ], p=p_brightness),

        # 弹性形变 (模拟钢板形变)
        A.ElasticTransform(
            alpha=1,
            sigma=50,
            alpha_affine=50,
            p=p_elastic
        ),

        # 模糊 (模拟相机抖动)
        A.OneOf([
            A.MotionBlur(blur_limit=3, p=1.0),
            A.MedianBlur(blur_limit=3, p=1.0),
            A.GaussianBlur(blur_limit=3, p=1.0),
        ], p=0.2),

        # 噪声 (模拟传感器噪声)
        A.OneOf([
            A.GaussNoise(var_limit=(10.0, 50.0), p=1.0),
            A.ISONoise(intensity=(0.1, 0.5), p=1.0),
        ], p=0.2),

        # 归一化
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),

        ToTensorV2()
    ]

    return A.Compose(transforms, is_check_shapes=False)


def get_validation_transforms(
    image_size: Tuple[int, int] = (256, 1600)
) -> A.Compose:
    """
    获取验证数据增强 (仅归一化)

    Args:
        image_size: 输出图像尺寸

    Returns:
        Albumentations Compose对象
    """
    transforms = [
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        ToTensorV2()
    ]

    return A.Compose(transforms, is_check_shapes=False)


def get_test_transforms(
    image_size: Tuple[int, int] = (256, 1600),
    tta: bool = False
) -> A.Compose:
    """
    获取测试数据增强

    Args:
        image_size: 输出图像尺寸
        tta: 是否使用测试时增强

    Returns:
        Albumentations Compose对象或列表
    """
    base_transforms = [
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        ToTensorV2()
    ]

    if not tta:
        return A.Compose(base_transforms, is_check_shapes=False)

    # TTA: 多种变换
    tta_transforms = [
        A.Compose(base_transforms),  # 原始
        A.Compose([A.HorizontalFlip(p=1.0)] + base_transforms),  # 水平翻转
        A.Compose([A.VerticalFlip(p=1.0)] + base_transforms),  # 垂直翻转
    ]

    return tta_transforms
