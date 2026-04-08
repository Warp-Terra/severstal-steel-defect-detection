"""
Phase 1: 数据探索与质量检查 (简化版)
生成数据分布统计，无需matplotlib
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

# 直接导入rle模块（避免依赖torch）
sys.path.insert(0, str(Path(__file__).parent.parent / 'src' / 'data'))
from rle import rle_decode, check_rle_validity


def analyze_dataset(
    train_csv_path: str,
    train_images_dir: str,
    output_dir: str = './eda_output'
):
    """执行完整的数据集分析"""
    print("=" * 60)
    print("Phase 1: 数据探索与质量检查")
    print("=" * 60)

    os.makedirs(output_dir, exist_ok=True)

    # 1. 加载数据
    print("\n[1/7] 加载数据...")
    df = pd.read_csv(train_csv_path)
    print(f"  ✓ 标注样本数: {len(df)}")
    print(f"  ✓ 列名: {df.columns.tolist()}")

    # 2. 基本统计
    print("\n[2/7] 基本统计...")
    unique_images = df['ImageId'].nunique()
    total_images = len(set(os.listdir(train_images_dir)))
    print(f"  ✓ CSV中唯一图像数: {unique_images}")
    print(f"  ✓ 实际图像文件数: {total_images}")
    print(f"\n  类别分布:")
    class_dist = df['ClassId'].value_counts().sort_index()
    for class_id, count in class_dist.items():
        print(f"    Class {class_id}: {count} 样本 ({count/len(df)*100:.1f}%)")

    # 3. 检查有缺陷 vs 无缺陷
    print("\n[3/7] 缺陷分布分析...")
    df['has_defect'] = df['EncodedPixels'].notna()
    defect_stats = df.groupby('ImageId')['has_defect'].any()
    num_with_defect = defect_stats.sum()
    num_without_defect = len(defect_stats) - num_with_defect
    print(f"  ✓ 有缺陷的图像: {num_with_defect} ({num_with_defect/len(defect_stats)*100:.1f}%)")
    print(f"  ✓ 无缺陷的图像: {num_without_defect} ({num_without_defect/len(defect_stats)*100:.1f}%)")

    # 每类缺陷数量
    class_defects = df[df['has_defect']].groupby('ClassId').size()
    print(f"\n  每类缺陷样本数:")
    for class_id in range(1, 5):
        count = class_defects.get(class_id, 0)
        pct = count / num_with_defect * 100 if num_with_defect > 0 else 0
        print(f"    Class {class_id}: {count} ({pct:.1f}%)")

    # 4. RLE有效性检查
    print("\n[4/7] RLE有效性检查...")
    invalid_rle = 0
    for rle in tqdm(df['EncodedPixels'].dropna(), desc="  检查RLE"):
        if not check_rle_validity(str(rle)):
            invalid_rle += 1
    print(f"  ✓ 无效RLE数量: {invalid_rle}")
    if invalid_rle == 0:
        print("  ✓ 所有RLE标注均有效!")

    # 5. 图像尺寸检查
    print("\n[5/7] 图像尺寸检查...")
    train_images_dir = Path(train_images_dir)
    sample_images = list(train_images_dir.glob('*.jpg'))[:20]

    sizes = []
    corrupted = 0
    for img_path in tqdm(sample_images, desc="  检查图像"):
        try:
            with Image.open(img_path) as img:
                sizes.append(img.size)
        except Exception as e:
            corrupted += 1
            print(f"  ⚠ 无法打开 {img_path.name}: {e}")

    if sizes:
        unique_sizes = set(sizes)
        print(f"  ✓ 检查了 {len(sizes)} 张图像")
        print(f"  ✓ 图像尺寸: {unique_sizes}")
        print(f"  ✓ 预期尺寸: (1600, 256)")
        if unique_sizes == {(1600, 256)}:
            print("  ✓ 所有图像尺寸一致且正确!")
        else:
            print(f"  ⚠ 发现 {len(unique_sizes)} 种不同尺寸")

    if corrupted > 0:
        print(f"  ⚠ 发现 {corrupted} 张损坏图像")

    # 6. 掩码像素统计
    print("\n[6/7] 掩码像素统计...")
    pixel_ratios = {i: [] for i in range(1, 5)}

    defect_df = df[df['has_defect']]
    sample_size = min(1000, len(defect_df))
    sample_df = defect_df.sample(sample_size, random_state=42)

    for _, row in tqdm(sample_df.iterrows(), total=len(sample_df), desc="  统计掩码"):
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
            print(f"      样本数: {len(ratios)}")
            print(f"      平均: {np.mean(ratios):.4f}%")
            print(f"      中位数: {np.median(ratios):.4f}%")
            print(f"      最小: {np.min(ratios):.4f}%")
            print(f"      最大: {np.max(ratios):.4f}%")
            print(f"      标准差: {np.std(ratios):.4f}%")
        else:
            print(f"    Class {class_id}: 无数据")

    # 7. 每图像多缺陷分析
    print("\n[7/7] 多缺陷分析...")
    defects_per_image = defect_df.groupby('ImageId')['ClassId'].nunique()
    print(f"  每图像缺陷类别数分布:")
    for n_classes in range(1, 5):
        count = (defects_per_image == n_classes).sum()
        pct = count / len(defects_per_image) * 100
        print(f"    {n_classes} 类缺陷: {count} 图像 ({pct:.1f}%)")

    # 保存统计结果
    print("\n[8/8] 保存统计结果...")

    # 创建详细统计DataFrame
    stats_data = []
    for class_id in range(1, 5):
        ratios = pixel_ratios[class_id]
        if ratios:
            stats_data.append({
                'class_id': class_id,
                'sample_count': len(ratios),
                'mean_pixel_ratio': np.mean(ratios),
                'median_pixel_ratio': np.median(ratios),
                'min_pixel_ratio': np.min(ratios),
                'max_pixel_ratio': np.max(ratios),
                'std_pixel_ratio': np.std(ratios)
            })

    stats_df = pd.DataFrame(stats_data)
    stats_path = f"{output_dir}/class_stats.csv"
    stats_df.to_csv(stats_path, index=False)
    print(f"  ✓ 类别统计已保存: {stats_path}")

    # 汇总统计
    summary = {
        'metric': [
            'total_annotations',
            'unique_images_in_csv',
            'actual_image_files',
            'images_with_defect',
            'images_without_defect',
            'class_1_count',
            'class_2_count',
            'class_3_count',
            'class_4_count',
            'invalid_rle_count',
            'corrupted_images'
        ],
        'value': [
            len(df),
            unique_images,
            total_images,
            num_with_defect,
            num_without_defect,
            class_defects.get(1, 0),
            class_defects.get(2, 0),
            class_defects.get(3, 0),
            class_defects.get(4, 0),
            invalid_rle,
            corrupted
        ]
    }
    summary_df = pd.DataFrame(summary)
    summary_path = f"{output_dir}/dataset_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"  ✓ 汇总统计已保存: {summary_path}")

    print("\n" + "=" * 60)
    print("Phase 1 数据探索完成!")
    print("=" * 60)

    return summary_df, stats_df


if __name__ == "__main__":
    # 配置路径
    TRAIN_CSV = "/home/xuanyi/develop/severstal-steel-defect-detection/train.csv"
    TRAIN_IMAGES = "/home/xuanyi/develop/severstal-steel-defect-detection/train_images"
    OUTPUT_DIR = "/home/xuanyi/develop/severstal-steel-defect-detection/data/processed/eda"

    # 运行分析
    summary, class_stats = analyze_dataset(TRAIN_CSV, TRAIN_IMAGES, OUTPUT_DIR)

    print("\n\n数据集汇总:")
    print(summary.to_string(index=False))
    print("\n\n类别详细统计:")
    print(class_stats.to_string(index=False))
