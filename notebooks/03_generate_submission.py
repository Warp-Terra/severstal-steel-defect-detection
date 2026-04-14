"""
生成 Kaggle 提交文件
加载训练好的模型，对测试集进行推理，生成 submission.csv
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))
from data.rle import rle_encode
from data.transforms import get_validation_transforms
from models.model_factory import create_model


def load_model(checkpoint_path: str, device: str = 'cuda', model_name: str = 'unet', encoder: str = 'efficientnet-b0'):
    """加载训练好的模型"""
    print(f"加载模型: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # 从 checkpoint 中恢复模型配置，如果可用
    checkpoint_config = checkpoint.get('config', {})
    model_config = {
        'name': checkpoint_config.get('model', {}).get('name', model_name),
        'encoder': checkpoint_config.get('model', {}).get('encoder', encoder),
        'num_classes': checkpoint_config.get('model', {}).get('classes', 4),
        'in_channels': checkpoint_config.get('model', {}).get('in_channels', 3),
        'encoder_weights': None,  # 加载 checkpoint 时不需要预训练权重
        'activation': None,
    }

    model = create_model(config=model_config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    print(f"模型加载成功 | 类型: {model_config['name']} | 编码器: {model_config['encoder']} | "
          f"Epoch: {checkpoint.get('epoch', 'N/A')} | Best Dice: {checkpoint.get('best_dice', 'N/A'):.4f}")
    return model


def predict_image(model, image_path: str, transform, device: str = 'cuda', tta: bool = False):
    """
    对单张图像进行预测

    Args:
        model: 加载好的模型
        image_path: 图像路径
        transform: 验证集变换
        device: 计算设备
        tta: 是否使用测试时增强

    Returns:
        预测掩码 (4, H, W)，值为 0-1 的概率
    """
    # 加载图像
    image = np.array(Image.open(image_path).convert('RGB'))

    if not tta:
        # 无 TTA
        augmented = transform(image=image)
        image_tensor = augmented['image'].unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(image_tensor)
            pred = torch.sigmoid(output).squeeze(0).cpu().numpy()
    else:
        # TTA: 水平翻转
        # 原始图像
        augmented = transform(image=image)
        image_tensor = augmented['image'].unsqueeze(0).to(device)

        # 水平翻转图像
        augmented_flip = transform(image=np.fliplr(image))
        image_tensor_flip = augmented_flip['image'].unsqueeze(0).to(device)

        with torch.no_grad():
            # 原始预测
            output1 = model(image_tensor)
            pred1 = torch.sigmoid(output1).squeeze(0).cpu().numpy()

            # 翻转预测
            output2 = model(image_tensor_flip)
            pred2 = torch.sigmoid(output2).squeeze(0).cpu().numpy()
            # 翻转回来
            pred2 = np.flip(pred2, axis=2)

            # 平均
            pred = (pred1 + pred2) / 2.0

    return pred


def generate_submission(
    checkpoint_path: str,
    test_images_dir: str,
    output_path: str,
    device: str = 'cuda',
    tta: bool = False,
    threshold: float = 0.5,
    model_name: str = 'unet',
    encoder: str = 'efficientnet-b0',
):
    """
    生成 Kaggle 提交文件

    Args:
        checkpoint_path: 模型检查点路径
        test_images_dir: 测试图像目录
        output_path: 输出 submission.csv 路径
        device: 计算设备
        tta: 是否使用测试时增强
        threshold: 二值化阈值
    """
    # 加载模型
    model = load_model(checkpoint_path, device, model_name, encoder)

    # 加载变换
    transform = get_validation_transforms()

    # 获取所有测试图像
    test_images_dir = Path(test_images_dir)
    test_images = sorted(list(test_images_dir.glob('*.jpg')))

    print(f"\n找到 {len(test_images)} 张测试图像")
    print(f"TTA: {'开启 (水平翻转)' if tta else '关闭'}")
    print(f"阈值: {threshold}")
    print(f"设备: {device}")

    # 存储结果
    results = []

    # 遍历测试图像
    for img_path in tqdm(test_images, desc="推理进度"):
        image_id = img_path.name

        # 预测
        pred = predict_image(model, str(img_path), transform, device, tta)

        # 对每个类别生成 RLE
        for class_id in range(1, 5):
            # 获取该类别的预测掩码
            mask = pred[class_id - 1]  # 0-indexed

            # 二值化
            binary_mask = (mask > threshold).astype(np.uint8)

            # 编码为 RLE
            if binary_mask.sum() == 0:
                # 无缺陷，空字符串
                rle = ''
            else:
                rle = rle_encode(binary_mask)

            # 添加到结果
            results.append({
                'ImageId_ClassId': f'{image_id}_{class_id}',
                'EncodedPixels': rle
            })

    # 创建 DataFrame
    submission_df = pd.DataFrame(results)

    # 保存
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission_df.to_csv(output_path, index=False)

    print(f"\n提交文件已生成: {output_path}")
    print(f"总行数: {len(submission_df)}")
    print(f"有缺陷的预测数: {(submission_df['EncodedPixels'] != '').sum()}")
    print(f"无缺陷的预测数: {(submission_df['EncodedPixels'] == '').sum()}")

    # 显示前 10 行
    print("\n前 10 行预览:")
    print(submission_df.head(10).to_string())

    return submission_df


def main():
    parser = argparse.ArgumentParser(description='Generate Kaggle submission')
    parser.add_argument('--checkpoint', type=str,
                        default='outputs/baseline_unet/checkpoints/best_model.pth',
                        help='Path to model checkpoint')
    parser.add_argument('--test-dir', type=str,
                        default='test_images',
                        help='Directory containing test images')
    parser.add_argument('--output', type=str,
                        default='submissions/submission_v1.csv',
                        help='Output submission CSV path')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda or cpu)')
    parser.add_argument('--tta', action='store_true',
                        help='Enable Test Time Augmentation (horizontal flip)')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Threshold for binary mask (0.0-1.0)')
    parser.add_argument('--model-name', type=str, default='unet',
                        help='Model name (unet or unetplusplus)')
    parser.add_argument('--encoder', type=str, default='efficientnet-b0',
                        help='Encoder name (e.g., efficientnet-b0, efficientnet-b4)')

    args = parser.parse_args()

    # 验证路径
    if not Path(args.checkpoint).exists():
        print(f"错误: 检查点文件不存在: {args.checkpoint}")
        sys.exit(1)

    if not Path(args.test_dir).exists():
        print(f"错误: 测试图像目录不存在: {args.test_dir}")
        sys.exit(1)

    # 生成提交
    generate_submission(
        checkpoint_path=args.checkpoint,
        test_images_dir=args.test_dir,
        output_path=args.output,
        device=args.device,
        tta=args.tta,
        threshold=args.threshold,
        model_name=args.model_name,
        encoder=args.encoder,
    )


if __name__ == '__main__':
    main()
