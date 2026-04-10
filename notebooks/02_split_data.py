"""
Phase 1: 训练/验证集划分
按图像级别划分，确保类别分布均衡
(无sklearn版本)
"""

import os
import sys
from pathlib import Path
from typing import Tuple
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / 'src' / 'data'))
from rle import rle_decode


def stratified_split_with_negative_samples(
    df: pd.DataFrame,
    unannotated_images: set,
    val_ratio: float = 0.2,
    negative_sample_ratio: float = 0.15,  # 负样本占总样本的比例
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    按图像中存在的缺陷类别进行分层划分，并将负样本（无缺陷图像）并入

    Args:
        df: 有标注的数据框
        unannotated_images: 无标注图像文件名集合
        val_ratio: 验证集比例
        negative_sample_ratio: 负样本占总样本的比例
        random_state: 随机种子
    """
    print("执行分层划分（含负样本）...")
    np.random.seed(random_state)

    # 获取每个图像的缺陷类别组合
    image_to_classes = defaultdict(list)
    for _, row in df.iterrows():
        image_to_classes[row['ImageId']].append(row['ClassId'])

    # 创建DataFrame用于划分
    image_data = []
    for img_id, classes in image_to_classes.items():
        image_data.append({
            'ImageId': img_id,
            'classes': tuple(sorted(classes)),
            'num_defects': len(classes)
        })
    image_df = pd.DataFrame(image_data)

    # 统计每种组合的图像数
    combo_counts = image_df['classes'].value_counts()
    print(f"正样本类别组合分布:")
    for combo, count in combo_counts.items():
        print(f"  {combo}: {count} 图像")

    # 分层划分正样本
    train_images = []
    val_images = []

    for combo in combo_counts.index:
        combo_images = image_df[image_df['classes'] == combo]['ImageId'].tolist()

        if len(combo_images) < 5:
            # 稀有组合全部放入训练集
            train_images.extend(combo_images)
        else:
            # 随机划分
            n_val = max(1, int(len(combo_images) * val_ratio))
            indices = np.random.permutation(len(combo_images))
            val_idx = indices[:n_val]
            train_idx = indices[n_val:]

            val_images.extend([combo_images[i] for i in val_idx])
            train_images.extend([combo_images[i] for i in train_idx])

    # 计算需要的负样本数量
    total_positive = len(train_images) + len(val_images)
    num_negative = int(total_positive * negative_sample_ratio / (1 - negative_sample_ratio))
    num_negative = min(num_negative, len(unannotated_images))

    print(f"\n负样本采样:")
    print(f"  可用无标注图像: {len(unannotated_images)}")
    print(f"  计划采样负样本: {num_negative} (占比 {negative_sample_ratio*100:.1f}%)")

    # 随机采样负样本
    negative_list = sorted(list(unannotated_images))
    np.random.shuffle(negative_list)
    selected_negative = negative_list[:num_negative]

    # 划分负样本到训练/验证集（保持相同的 val_ratio）
    n_negative_val = max(1, int(len(selected_negative) * val_ratio))
    negative_val = selected_negative[:n_negative_val]
    negative_train = selected_negative[n_negative_val:]

    train_images.extend(negative_train)
    val_images.extend(negative_val)

    print(f"  训练集负样本: {len(negative_train)}")
    print(f"  验证集负样本: {len(negative_val)}")

    # 根据图像ID划分DataFrame（正样本）
    train_df_positive = df[df['ImageId'].isin(train_images)].copy()
    val_df_positive = df[df['ImageId'].isin(val_images)].copy()

    # 为负样本创建DataFrame（全空标注，需要4行，每类一行）
    negative_train_rows = []
    for img_id in negative_train:
        for class_id in range(1, 5):
            negative_train_rows.append({'ImageId': img_id, 'ClassId': class_id, 'EncodedPixels': np.nan})
    negative_train_df = pd.DataFrame(negative_train_rows)

    negative_val_rows = []
    for img_id in negative_val:
        for class_id in range(1, 5):
            negative_val_rows.append({'ImageId': img_id, 'ClassId': class_id, 'EncodedPixels': np.nan})
    negative_val_df = pd.DataFrame(negative_val_rows)

    # 合并正样本和负样本
    train_df = pd.concat([train_df_positive, negative_train_df], ignore_index=True)
    val_df = pd.concat([val_df_positive, negative_val_df], ignore_index=True)

    return train_df, val_df


def analyze_split(train_df: pd.DataFrame, val_df: pd.DataFrame):
    """分析划分结果（含负样本统计）"""
    print("\n" + "=" * 60)
    print("划分结果分析")
    print("=" * 60)

    # 区分正样本和负样本
    train_positive = train_df[train_df['EncodedPixels'].notna()]
    train_negative = train_df[train_df['EncodedPixels'].isna()]
    val_positive = val_df[val_df['EncodedPixels'].notna()]
    val_negative = val_df[val_df['EncodedPixels'].isna()]

    train_images = train_df['ImageId'].nunique()
    val_images = val_df['ImageId'].nunique()
    total = train_images + val_images

    print(f"\n图像数量:")
    print(f"  训练集: {train_images} ({train_images/total*100:.1f}%)")
    print(f"    - 正样本: {train_positive['ImageId'].nunique()}")
    print(f"    - 负样本: {train_negative['ImageId'].nunique()}")
    print(f"  验证集: {val_images} ({val_images/total*100:.1f}%)")
    print(f"    - 正样本: {val_positive['ImageId'].nunique()}")
    print(f"    - 负样本: {val_negative['ImageId'].nunique()}")

    print(f"\n标注样本数量:")
    print(f"  训练集: {len(train_df)} ({len(train_df)/(len(train_df)+len(val_df))*100:.1f}%)")
    print(f"  验证集: {len(val_df)} ({len(val_df)/(len(train_df)+len(val_df))*100:.1f}%)")

    print(f"\n训练集类别分布（仅正样本）:")
    train_dist = train_positive['ClassId'].value_counts().sort_index()
    for class_id, count in train_dist.items():
        total_class = train_positive[train_positive['ClassId'] == class_id].shape[0] + \
                     val_positive[val_positive['ClassId'] == class_id].shape[0]
        print(f"  Class {class_id}: {count} / {total_class} ({count/total_class*100:.1f}%)")

    print(f"\n验证集类别分布（仅正样本）:")
    val_dist = val_positive['ClassId'].value_counts().sort_index()
    for class_id, count in val_dist.items():
        total_class = train_positive[train_positive['ClassId'] == class_id].shape[0] + \
                     val_positive[val_positive['ClassId'] == class_id].shape[0]
        print(f"  Class {class_id}: {count} / {total_class} ({count/total_class*100:.1f}%)")


def create_split_with_negative_samples(
    train_csv_path: str,
    train_images_dir: str,
    output_dir: str,
    val_ratio: float = 0.2,
    negative_sample_ratio: float = 0.15,
    random_state: int = 42
):
    """创建训练/验证划分（包含负样本）"""
    print("=" * 60)
    print("Phase 1: 数据划分（含负样本）")
    print("=" * 60)

    os.makedirs(output_dir, exist_ok=True)

    # 1. 加载数据
    print("\n[1/4] 加载数据...")
    df = pd.read_csv(train_csv_path)
    print(f"  ✓ 原始标注数: {len(df)}")

    # 2. 识别所有图像
    print("\n[2/4] 识别图像文件...")
    train_images_dir = Path(train_images_dir)
    all_image_files = set(f.name for f in train_images_dir.glob('*.jpg'))
    print(f"  ✓ 总图像文件数: {len(all_image_files)}")

    # CSV中标注的图像
    annotated_images = set(df['ImageId'].unique())
    print(f"  ✓ 有标注的图像: {len(annotated_images)}")

    # 无标注的图像（负样本）
    unannotated_images = all_image_files - annotated_images
    print(f"  ✓ 无标注图像: {len(unannotated_images)}")

    # 3. 进行分层划分（包含负样本）
    print("\n[3/4] 执行分层划分...")
    train_df, val_df = stratified_split_with_negative_samples(
        df, unannotated_images, val_ratio, negative_sample_ratio, random_state
    )

    # 4. 分析划分结果
    print("\n[4/4] 分析划分结果...")
    analyze_split(train_df, val_df)

    # 5. 保存划分结果
    train_path = f"{output_dir}/train_split.csv"
    val_path = f"{output_dir}/val_split.csv"

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)

    print(f"\n  ✓ 训练集保存: {train_path}")
    print(f"  ✓ 验证集保存: {val_path}")

    train_positive = train_df[train_df['EncodedPixels'].notna()]
    train_negative = train_df[train_df['EncodedPixels'].isna()]
    val_positive = val_df[val_df['EncodedPixels'].notna()]
    val_negative = val_df[val_df['EncodedPixels'].isna()]

    # 6. 保存剩余的无标注图像列表（未被采样的负样本）
    remaining_unannotated = unannotated_images - set(train_negative['ImageId'].unique()) - set(val_negative['ImageId'].unique())
    if remaining_unannotated:
        unannotated_path = f"{output_dir}/unannotated_images_remaining.txt"
        with open(unannotated_path, 'w') as f:
            for img in sorted(remaining_unannotated):
                f.write(f"{img}\n")
        print(f"  ✓ 剩余无标注图像列表: {unannotated_path} ({len(remaining_unannotated)} 张)")

    # 7. 创建划分统计
    stats = {
        'split': ['train', 'val', 'total'],
        'num_images': [
            train_df['ImageId'].nunique(),
            val_df['ImageId'].nunique(),
            train_df['ImageId'].nunique() + val_df['ImageId'].nunique()
        ],
        'num_positive_images': [
            train_positive['ImageId'].nunique(),
            val_positive['ImageId'].nunique(),
            train_positive['ImageId'].nunique() + val_positive['ImageId'].nunique()
        ],
        'num_negative_images': [
            train_negative['ImageId'].nunique(),
            val_negative['ImageId'].nunique(),
            train_negative['ImageId'].nunique() + val_negative['ImageId'].nunique()
        ],
        'num_annotations': [
            len(train_df),
            len(val_df),
            len(train_df) + len(val_df)
        ]
    }
    for class_id in range(1, 5):
        stats[f'class_{class_id}'] = [
            len(train_positive[train_positive['ClassId'] == class_id]),
            len(val_positive[val_positive['ClassId'] == class_id]),
            len(train_positive[train_positive['ClassId'] == class_id]) + len(val_positive[val_positive['ClassId'] == class_id])
        ]

    stats_df = pd.DataFrame(stats)
    stats_path = f"{output_dir}/split_stats.csv"
    stats_df.to_csv(stats_path, index=False)
    print(f"  ✓ 划分统计: {stats_path}")

    print("\n" + "=" * 60)
    print("数据划分完成!")
    print("=" * 60)

    return train_df, val_df


if __name__ == "__main__":
    # 配置
    TRAIN_CSV = "/home/xuanyi/develop/severstal-steel-defect-detection/train.csv"
    TRAIN_IMAGES = "/home/xuanyi/develop/severstal-steel-defect-detection/train_images"
    OUTPUT_DIR = "/home/xuanyi/develop/severstal-steel-defect-detection/data/splits"

    # 执行划分
    train_df, val_df = create_split_with_negative_samples(
        TRAIN_CSV,
        TRAIN_IMAGES,
        OUTPUT_DIR,
        val_ratio=0.2,
        random_state=42
    )
