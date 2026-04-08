"""
快速训练测试脚本
使用 mock 数据验证训练流程 (WSL 开发用)
"""

import sys
import torch
import tempfile
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.unet import UNet
from src.training.trainer import Trainer


class QuickTestDataset:
    """快速测试数据集 (小图像，少量样本)"""

    def __init__(self, num_samples=8, img_size=(64, 64)):
        self.num_samples = num_samples
        self.img_size = img_size

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        image = torch.randn(3, *self.img_size)
        mask = torch.randint(0, 2, (4, *self.img_size)).float()
        return image, mask


def quick_train_test():
    """快速训练测试"""
    print("=" * 60)
    print("快速训练测试 (WSL 开发验证)")
    print("=" * 60)

    # 创建小模型
    print("\n1. 创建模型...")
    model = UNet(
        encoder_name='efficientnet-b0',
        encoder_weights=None,  # 不加载预训练权重，更快
        classes=4
    )

    info = model.get_info()
    print(f"   模型参数: {info['total_params']:,}")

    # 创建训练器
    print("\n2. 创建训练器...")
    trainer = Trainer(
        model=model,
        device='cpu',
        num_classes=4,
        learning_rate=0.001,
        grad_accumulation=1
    )
    print(f"   设备: {trainer.device}")
    print(f"   混合精度: {trainer.use_amp}")

    # 创建 mock 数据
    print("\n3. 创建 mock 数据...")
    train_dataset = QuickTestDataset(num_samples=8, img_size=(64, 64))
    val_dataset = QuickTestDataset(num_samples=4, img_size=(64, 64))

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=2, shuffle=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=2, shuffle=False
    )
    print(f"   训练样本: {len(train_dataset)}")
    print(f"   验证样本: {len(val_dataset)}")

    # 训练 3 个 epochs
    print("\n4. 开始训练 (3 epochs)...")
    with tempfile.TemporaryDirectory() as tmpdir:
        history = trainer.fit(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=3,
            checkpoint_dir=tmpdir,
            early_stopping_patience=5
        )

        print(f"\n5. 训练结果:")
        print(f"   最终训练 Loss: {history[-1]['train_loss']:.4f}")
        print(f"   最终验证 Loss: {history[-1]['val_loss']:.4f}")
        print(f"   最佳验证 Dice: {trainer.best_dice:.4f}")
        print(f"   检查点保存至: {tmpdir}")

    print("\n" + "=" * 60)
    print("✅ 快速训练测试通过!")
    print("=" * 60)
    print("\n说明:")
    print("  - 此测试使用 mock 数据 (64x64 小图像)")
    print("  - 仅用于验证训练流程正确性")
    print("  - 实际训练请在 Jetson 上使用完整数据")
    print("=" * 60)

    return True


if __name__ == '__main__':
    try:
        quick_train_test()
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
