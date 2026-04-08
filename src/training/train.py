"""
训练脚本入口
支持从配置文件启动训练
"""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ..data.dataset import SteelDataset
from ..data.transforms import get_training_transforms, get_validation_transforms
from ..models.model_factory import create_model
from .trainer import Trainer


def load_config(config_path: str) -> dict:
    """加载配置文件"""
    with open(config_path, 'r') as f:
        return json.load(f)


def create_dataloaders(config: dict):
    """创建数据加载器"""
    import pandas as pd

    # 加载数据划分
    train_df = pd.read_csv(config['data']['train_split'])
    val_df = pd.read_csv(config['data']['val_split'])

    # 创建数据集
    train_dataset = SteelDataset(
        df=train_df,
        images_dir=config['data']['train_images_dir'],
        transforms=get_training_transforms(),
        phase='train'
    )

    val_dataset = SteelDataset(
        df=val_df,
        images_dir=config['data']['train_images_dir'],
        transforms=get_validation_transforms(),
        phase='val'
    )

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=config['training']['num_workers'],
        pin_memory=False  # Jetson 不需要
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=config['training']['num_workers'],
        pin_memory=False
    )

    return train_loader, val_loader


def main():
    parser = argparse.ArgumentParser(description='Train segmentation model')
    parser.add_argument('--config', type=str, required=True,
                        help='Path to config file')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda or cpu)')

    args = parser.parse_args()

    # 加载配置
    config = load_config(args.config)
    print(f"配置加载成功: {args.config}")

    # 创建输出目录
    output_dir = Path(config['training']['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)

    # 保存配置副本
    with open(output_dir / 'config.json', 'w') as f:
        json.dump(config, f, indent=2)

    # 创建数据加载器
    print("创建数据加载器...")
    train_loader, val_loader = create_dataloaders(config)
    print(f"训练样本: {len(train_loader.dataset)}")
    print(f"验证样本: {len(val_loader.dataset)}")

    # 创建模型
    print("创建模型...")
    model = create_model(config['model'])
    model_info = model.get_info() if hasattr(model, 'get_info') else {}
    print(f"模型参数: {model_info.get('total_params', 'N/A'):,}")

    # 创建训练器
    trainer = Trainer(
        model=model,
        device=args.device,
        num_classes=config['model']['num_classes'],
        learning_rate=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay'],
        grad_accumulation=config['training'].get('grad_accumulation', 1),
        use_amp=config['training'].get('use_amp', False)
    )

    # 恢复检查点
    if args.resume:
        print(f"恢复检查点: {args.resume}")
        trainer.load_checkpoint(Path(args.resume))

    # 开始训练
    print("\n开始训练...")
    history = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=config['training']['epochs'],
        checkpoint_dir=output_dir / 'checkpoints',
        early_stopping_patience=config['training'].get('early_stopping_patience', 10)
    )

    print("\n训练完成!")
    print(f"最佳验证 Dice: {trainer.best_dice:.4f}")
    print(f"检查点保存至: {output_dir / 'checkpoints'}")


if __name__ == '__main__':
    main()
