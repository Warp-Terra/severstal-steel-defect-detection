"""
RLE (Run Length Encoding) 编解码工具
用于处理Severstal数据集的分割掩码标注
"""

import numpy as np
from typing import Optional, List, Tuple


def rle_decode(mask_rle: str, shape: Tuple[int, int] = (256, 1600)) -> np.ndarray:
    """
    将RLE字符串解码为二进制掩码

    Args:
        mask_rle: RLE编码字符串，格式如 "1 3 10 5 ..."
        shape: 输出掩码的形状 (height, width)，默认为 (256, 1600)

    Returns:
        二进制掩码数组，形状为shape

    Example:
        >>> mask = rle_decode("29102 12 29346 24", shape=(256, 1600))
        >>> mask.shape
        (256, 1600)
    """
    if pd.isna(mask_rle) or mask_rle == '':
        return np.zeros(shape, dtype=np.uint8)

    s = mask_rle.split()
    starts = np.asarray(s[0::2], dtype=int)
    lengths = np.asarray(s[1::2], dtype=int)

    starts -= 1  # RLE是1-indexed，转为0-indexed
    ends = starts + lengths

    img = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    for lo, hi in zip(starts, ends):
        img[lo:hi] = 1

    # Severstal 数据集使用列优先 RLE 编码
    # 需要 reshape 为 (width, height) 然后转置为 (height, width)
    return img.reshape(shape[1], shape[0]).T


def rle_encode(mask: np.ndarray) -> str:
    """
    将二进制掩码编码为RLE字符串

    Args:
        mask: 二进制掩码数组，形状为 (height, width)

    Returns:
        RLE编码字符串

    Example:
        >>> mask = np.array([[0, 0, 1, 1], [1, 0, 0, 1]])
        >>> rle_encode(mask)
        '3 2 5 1 8 1'
    """
    # Severstal 数据集使用列优先 RLE 编码
    # 编码时需要先转置，然后按列优先展平
    pixels = mask.T.flatten()
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return ' '.join(str(x) for x in runs)


def masks_to_rle(masks: np.ndarray) -> List[str]:
    """
    将多类别掩码编码为RLE字符串列表

    Args:
        masks: 形状为 (num_classes, H, W) 的掩码数组

    Returns:
        RLE字符串列表，长度为num_classes
    """
    return [rle_encode(masks[i]) for i in range(masks.shape[0])]


def rle_to_masks(rle_list: List[str], shape: Tuple[int, int] = (256, 1600)) -> np.ndarray:
    """
    将RLE字符串列表解码为多类别掩码

    Args:
        rle_list: RLE字符串列表
        shape: 掩码形状

    Returns:
        形状为 (len(rle_list), H, W) 的掩码数组
    """
    masks = np.zeros((len(rle_list), *shape), dtype=np.uint8)
    for i, rle in enumerate(rle_list):
        masks[i] = rle_decode(rle, shape)
    return masks


def check_rle_validity(rle_string: str) -> bool:
    """
    检查RLE字符串是否有效

    Args:
        rle_string: RLE编码字符串

    Returns:
        是否有效
    """
    if pd.isna(rle_string) or rle_string == '':
        return True  # 空值表示无缺陷

    try:
        parts = rle_string.split()
        if len(parts) % 2 != 0:
            return False

        starts = np.asarray(parts[0::2], dtype=int)
        lengths = np.asarray(parts[1::2], dtype=int)

        # 检查基本约束
        if np.any(starts < 1) or np.any(lengths < 1):
            return False

        return True
    except Exception:
        return False


# 延迟导入pandas，避免循环依赖
import pandas as pd


if __name__ == "__main__":
    # 简单测试
    print("Testing RLE encode/decode...")

    # 创建一个简单掩码
    test_mask = np.zeros((256, 1600), dtype=np.uint8)
    test_mask[100:110, 500:600] = 1

    # 编码
    rle = rle_encode(test_mask)
    print(f"Encoded RLE: {rle[:50]}...")

    # 解码
    decoded = rle_decode(rle, shape=(256, 1600))

    # 验证
    assert np.array_equal(test_mask, decoded), "RLE encode/decode failed!"
    print("✓ RLE encode/decode test passed!")

    # 测试空值处理
    empty_mask = rle_decode('', shape=(256, 1600))
    assert empty_mask.sum() == 0, "Empty RLE should produce zero mask!"
    print("✓ Empty RLE test passed!")

    print("\nAll tests passed!")
