"""
UNet++ B4 训练入口
使用 Focal Loss 和边界加权
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
from src.data.dataset import SteelDataset
from src.data.transforms import get_training_transforms, get_validation_transforms
from src.models.unetpp import UNetPlusPlus
from src.training.trainer_unetpp import TrainerUNetPP


def load_config(config_path: str) -> dict:
    """加载配置文件"""
    with open(config_path, 'r') as f:
        return json.load(f)


def create_dataloaders(config: dict):
    """创建数据加载器"""
    data_config = config['data']

    # 读取CSV
    train_df = pd.read_csv(data_config['train_split'])
    val_df = pd.read_csv(data_config['val_split'])

    # 训练集
    train_dataset = SteelDataset(
        df=train_df,
        images_dir=data_config['train_images_dir'],
        transforms=get_training_transforms(),
        phase='train'
    )

    # 验证集
    val_dataset = SteelDataset(
        df=val_df,
        images_dir=data_config['train_images_dir'],
        transforms=get_validation_transforms(),
        phase='val'
    )

    # DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=data_config['num_workers'],
        pin_memory=data_config['pin_memory'],
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=data_config['num_workers'],
        pin_memory=data_config['pin_memory'],
    )

    return train_loader, val_loader


def main():
    parser = argparse.ArgumentParser(description='Train UNet++ B4 model')
    parser.add_argument('--config', type=str, default='configs/train_unetpp_b4.json',
                        help='Path to config file')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda or cpu)')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    args = parser.parse_args()

    # 加载配置
    config = load_config(args.config)
    print(f"配置已加载: {args.config}")
    print(f"模型: UNet++ with {config['model']['encoder']}")
    print(f"Loss: {config['loss']['type']}")

    checkpoint_dir = Path(config['output']['checkpoint_dir'])
    output_dir = checkpoint_dir.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / 'config.json', 'w') as f:
        json.dump(config, f, indent=2)

    # 创建设备
    device = args.device
    if device == 'cuda' and not torch.cuda.is_available():
        print("⚠️ CUDA不可用，切换到CPU")
        device = 'cpu'

    # 创建数据加载器
    print("\n创建数据加载器...")
    train_loader, val_loader = create_dataloaders(config)
    print(f"训练样本: {len(train_loader.dataset)}")
    print(f"验证样本: {len(val_loader.dataset)}")

    # 创建模型
    print("\n创建模型...")
    model = UNetPlusPlus(
        encoder_name=config['model']['encoder'],
        encoder_weights=config['model']['encoder_weights'],
        in_channels=config['model']['in_channels'],
        classes=config['model']['classes'],
        activation=config['model']['activation'],
    )
    model_info = model.get_model_info()
    print(f"总参数: {model_info['total_params']:,}")
    print(f"可训练参数: {model_info['trainable_params']:,}")

    # 创建训练器
    print("\n创建训练器...")
    trainer = TrainerUNetPP(
        model=model,
        device=device,
        num_classes=config['model']['classes'],
        learning_rate=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay'],
        grad_accumulation=config['training']['grad_accumulation'],
        use_amp=config['training']['use_amp'],
        loss_config=config['loss'],
        checkpoint_config=config,
    )

    # 恢复训练
    start_epoch = 0
    patience_counter = 0
    if args.resume:
        print(f"\n恢复训练: {args.resume}")
        trainer.load_checkpoint(Path(args.resume))
        start_epoch = trainer.epoch  # 从保存的epoch继续
        patience_counter = trainer.patience_counter
        print(f"将从 Epoch {start_epoch + 1} 继续训练")

    # 开始训练
    print("\n开始训练...")
    history = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=config['training']['epochs'],
        checkpoint_dir=checkpoint_dir,
        early_stopping_patience=config['training']['early_stopping_patience'],
        start_epoch=start_epoch,
        patience_counter=patience_counter,
    )

    print(f"\n{'='*60}")
    print("训练完成!")
    print(f"最佳验证 Dice: {trainer.best_dice:.4f}")
    print(f"检查点保存: {config['output']['checkpoint_dir']}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
