"""
Phase 1: 数据探索与质量检查
生成数据分布统计和可视化
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm

# 添加src到路径
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))
from data.rle import rle_decode, check_rle_validity


def analyze_dataset(
    train_csv_path: str,
    train_images_dir: str,
    output_dir: str = './eda_output'
):
    """
    执行完整的数据集分析

    Args:
        train_csv_path: train.csv路径
        train_images_dir: 训练图像目录
        output_dir: 输出目录
    """
    print("=" * 60)
    print("Phase 1: 数据探索与质量检查")
    print("=" * 60)

    os.makedirs(output_dir, exist_ok=True)

    # 1. 加载数据
    print("\n[1/7] 加载数据...")
    df = pd.read_csv(train_csv_path)
    print(f"  标注样本数: {len(df)}")
    print(f"  列名: {df.columns.tolist()}")
    print(f"  前5行:\n{df.head()}")

    # 2. 基本统计
    print("\n[2/7] 基本统计...")
    unique_images = df['ImageId'].nunique()
    print(f"  唯一图像数: {unique_images}")
    print(f"  类别分布:")
    print(df['ClassId'].value_counts().sort_index())

    # 3. 检查有缺陷 vs 无缺陷
    print("\n[3/7] 缺陷分布分析...")
    df['has_defect'] = df['EncodedPixels'].notna()
    defect_stats = df.groupby('ImageId')['has_defect'].any()
    num_with_defect = defect_stats.sum()
    num_without_defect = len(defect_stats) - num_with_defect
    print(f"  有缺陷的图像: {num_with_defect} ({num_with_defect/len(defect_stats)*100:.1f}%)")
    print(f"  无缺陷的图像: {num_without_defect} ({num_without_defect/len(defect_stats)*100:.1f}%)")

    # 每类缺陷数量
    class_defects = df[df['has_defect']].groupby('ClassId').size()
    print(f"\n  每类缺陷样本数:")
    for class_id in range(1, 5):
        count = class_defects.get(class_id, 0)
        print(f"    Class {class_id}: {count}")

    # 4. RLE有效性检查
    print("\n[4/7] RLE有效性检查...")
    invalid_rle = 0
    for rle in tqdm(df['EncodedPixels'].dropna(), desc="检查RLE"):
        if not check_rle_validity(str(rle)):
            invalid_rle += 1
    print(f"  无效RLE数量: {invalid_rle}")

    # 5. 图像尺寸检查
    print("\n[5/7] 图像尺寸检查...")
    train_images_dir = Path(train_images_dir)
    sample_images = list(train_images_dir.glob('*.jpg'))[:10]

    sizes = []
    for img_path in tqdm(sample_images, desc="检查图像尺寸"):
        try:
            with Image.open(img_path) as img:
                sizes.append(img.size)
        except Exception as e:
            print(f"  错误: 无法打开 {img_path}: {e}")

    if sizes:
        unique_sizes = set(sizes)
        print(f"  样本图像尺寸: {unique_sizes}")
        print(f"  预期尺寸: (1600, 256)")

    # 6. 掩码像素统计
    print("\n[6/7] 掩码像素统计...")
    pixel_ratios = {i: [] for i in range(1, 5)}

    sample_df = df[df['has_defect']].sample(min(1000, len(df[df['has_defect']])))
    for _, row in tqdm(sample_df.iterrows(), total=len(sample_df), desc="统计掩码像素"):
        class_id = row['ClassId']
        rle = row['EncodedPixels']
        if pd.notna(rle):
            mask = rle_decode(str(rle), shape=(256, 1600))
            ratio = mask.sum() / mask.size * 100
            pixel_ratios[class_id].append(ratio)

    print(f"\n  缺陷像素占比统计 (%):")
    for class_id in range(1, 5):
        ratios = pixel_ratios[class_id]
        if ratios:
            print(f"    Class {class_id}:")
            print(f"      平均: {np.mean(ratios):.2f}%")
            print(f"      中位数: {np.median(ratios):.2f}%")
            print(f"      最小: {np.min(ratios):.2f}%")
            print(f"      最大: {np.max(ratios):.2f}%")
        else:
            print(f"    Class {class_id}: 无数据")

    # 7. 保存统计结果
    print("\n[7/7] 保存统计结果...")
    stats = {
        'total_annotations': len(df),
        'unique_images': unique_images,
        'images_with_defect': num_with_defect,
        'images_without_defect': num_without_defect,
        'class_distribution': df['ClassId'].value_counts().to_dict(),
        'invalid_rle_count': invalid_rle,
    }

    stats_df = pd.DataFrame([stats])
    stats_df.to_csv(f"{output_dir}/dataset_stats.csv", index=False)
    print(f"  统计结果已保存到: {output_dir}/dataset_stats.csv")

    # 可视化
    print("\n生成可视化图表...")

    # 类别分布图
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 1. 类别分布
    ax = axes[0, 0]
    class_counts = df['ClassId'].value_counts().sort_index()
    ax.bar(class_counts.index, class_counts.values)
    ax.set_xlabel('Class ID')
    ax.set_ylabel('Count')
    ax.set_title('Class Distribution')
    ax.set_xticks([1, 2, 3, 4])

    # 2. 有缺陷 vs 无缺陷
    ax = axes[0, 1]
    ax.pie(
        [num_with_defect, num_without_defect],
        labels=['With Defect', 'Without Defect'],
        autopct='%1.1f%%'
    )
    ax.set_title('Defect Presence')

    # 3. 每类缺陷像素占比分布
    ax = axes[1, 0]
    for class_id in range(1, 5):
        ratios = pixel_ratios[class_id]
        if ratios:
            ax.hist(ratios, bins=30, alpha=0.5, label=f'Class {class_id}')
    ax.set_xlabel('Pixel Ratio (%)')
    ax.set_ylabel('Frequency')
    ax.set_title('Defect Pixel Ratio Distribution')
    ax.legend()

    # 4. 每图像缺陷类别数
    ax = axes[1, 1]
    defects_per_image = df[df['has_defect']].groupby('ImageId')['ClassId'].nunique()
    ax.hist(defects_per_image, bins=[0.5, 1.5, 2.5, 3.5, 4.5], edgecolor='black')
    ax.set_xlabel('Number of Defect Classes per Image')
    ax.set_ylabel('Count')
    ax.set_title('Defect Classes per Image')
    ax.set_xticks([1, 2, 3, 4])

    plt.tight_layout()
    plt.savefig(f"{output_dir}/eda_plots.png", dpi=150, bbox_inches='tight')
    print(f"  图表已保存到: {output_dir}/eda_plots.png")

    print("\n" + "=" * 60)
    print("数据探索完成!")
    print("=" * 60)

    return stats


if __name__ == "__main__":
    # 配置路径
    TRAIN_CSV = "/home/xuanyi/develop/severstal-steel-defect-detection/train.csv"
    TRAIN_IMAGES = "/home/xuanyi/develop/severstal-steel-defect-detection/train_images"
    OUTPUT_DIR = "/home/xuanyi/develop/severstal-steel-defect-detection/data/processed/eda"

    # 运行分析
    stats = analyze_dataset(TRAIN_CSV, TRAIN_IMAGES, OUTPUT_DIR)
    print(f"\n统计摘要: {stats}")
