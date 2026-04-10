"""
训练器模块单元测试
支持快速测试模式 (小批量、小图像)
"""

import pytest
import torch
import numpy as np
from pathlib import Path


class MockDataset:
    """Mock数据集用于快速测试"""
    def __init__(self, num_samples=10, img_size=(64, 64)):
        self.num_samples = num_samples
        self.img_size = img_size

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # 生成随机数据 (小尺寸，快速)
        image = torch.randn(3, *self.img_size)
        mask = torch.randint(0, 2, (4, *self.img_size)).float()
        return image, mask


def test_trainer_import():
    """测试 Trainer 可以导入"""
    from src.training.trainer import Trainer
    assert True


def test_trainer_initialization():
    """测试 Trainer 可以初始化"""
    from src.training.trainer import Trainer
    from src.models.unet import UNet

    model = UNet(
        encoder_name='efficientnet-b0',
        encoder_weights=None,
        classes=4
    )

    trainer = Trainer(
        model=model,
        device='cpu',
        num_classes=4
    )
    assert trainer is not None
    assert trainer.device == 'cpu'


def test_trainer_train_epoch():
    """测试训练一个 epoch (mock数据)"""
    from src.training.trainer import Trainer
    from src.models.unet import UNet

    # 创建小模型
    model = UNet(
        encoder_name='efficientnet-b0',
        encoder_weights=None,
        classes=4
    )

    trainer = Trainer(
        model=model,
        device='cpu',
        num_classes=4,
        learning_rate=0.001
    )

    # 创建 mock 数据加载器
    mock_dataset = MockDataset(num_samples=4, img_size=(64, 64))
    train_loader = torch.utils.data.DataLoader(
        mock_dataset,
        batch_size=2,
        shuffle=False
    )

    # 训练一个 epoch
    metrics = trainer.train_epoch(train_loader)

    # 验证返回的指标
    assert 'loss' in metrics
    assert 'dice' in metrics
    assert metrics['loss'] > 0
    assert 0 <= metrics['dice'] <= 1


def test_trainer_validate():
    """测试验证流程"""
    from src.training.trainer import Trainer
    from src.models.unet import UNet

    model = UNet(
        encoder_name='efficientnet-b0',
        encoder_weights=None,
        classes=4
    )

    trainer = Trainer(
        model=model,
        device='cpu',
        num_classes=4
    )

    # 创建 mock 验证数据
    mock_dataset = MockDataset(num_samples=4, img_size=(64, 64))
    val_loader = torch.utils.data.DataLoader(
        mock_dataset,
        batch_size=2,
        shuffle=False
    )

    # 验证
    metrics = trainer.validate(val_loader)

    assert 'loss' in metrics
    assert 'dice' in metrics
    assert 'soft_dice' in metrics
    assert 'dice_per_class' in metrics
    assert len(metrics['dice_per_class']) == 4


def test_calculate_dice_soft_uses_probabilities():
    """测试 soft dice 不会退化为 hard dice"""
    from src.training.trainer import calculate_dice

    pred = torch.tensor([[[[0.2, -0.2], [2.0, -2.0]]]])
    target = torch.tensor([[[[1.0, 0.0], [1.0, 0.0]]]])

    hard_dice = calculate_dice(pred, target)
    soft_dice = calculate_dice(pred, target, use_sigmoid=True, use_threshold=False)

    assert hard_dice == pytest.approx(1.0)
    assert 0.0 < soft_dice < hard_dice


def test_combined_loss_accepts_multichannel_pos_weight():
    """测试多通道分割输入下 pos_weight 可正确广播"""
    from src.training.trainer import CombinedLoss

    criterion = CombinedLoss(device='cpu')
    pred = torch.randn(2, 4, 8, 8)
    target = torch.randint(0, 2, (2, 4, 8, 8)).float()

    loss = criterion(pred, target)

    assert loss.item() > 0


def test_trainer_save_checkpoint():
    """测试保存检查点"""
    from src.training.trainer import Trainer
    from src.models.unet import UNet
    import tempfile
    import os

    model = UNet(
        encoder_name='efficientnet-b0',
        encoder_weights=None,
        classes=4
    )

    trainer = Trainer(
        model=model,
        device='cpu',
        num_classes=4
    )

    # 创建临时目录
    with tempfile.TemporaryDirectory() as tmpdir:
        checkpoint_path = Path(tmpdir) / "test_checkpoint.pth"

        # 模拟一些训练状态
        trainer.epoch = 5
        trainer.best_dice = 0.75

        # 保存检查点
        trainer.save_checkpoint(checkpoint_path, is_best=True)

        # 验证文件存在
        assert checkpoint_path.exists()

        # 验证可以加载
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        assert 'epoch' in checkpoint
        assert 'model_state_dict' in checkpoint
        assert 'optimizer_state_dict' in checkpoint
        assert checkpoint['epoch'] == 5


def test_trainer_load_checkpoint():
    """测试加载检查点"""
    from src.training.trainer import Trainer
    from src.models.unet import UNet
    import tempfile

    model = UNet(
        encoder_name='efficientnet-b0',
        encoder_weights=None,
        classes=4
    )

    trainer = Trainer(
        model=model,
        device='cpu',
        num_classes=4
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        checkpoint_path = Path(tmpdir) / "test_checkpoint.pth"

        # 先保存
        trainer.epoch = 3
        trainer.best_dice = 0.65
        trainer.save_checkpoint(checkpoint_path)

        # 创建新的 trainer 并加载
        model2 = UNet(
            encoder_name='efficientnet-b0',
            encoder_weights=None,
            classes=4
        )
        trainer2 = Trainer(
            model=model2,
            device='cpu',
            num_classes=4
        )

        trainer2.load_checkpoint(checkpoint_path)

        # 验证状态恢复
        assert trainer2.epoch == 3
        assert trainer2.best_dice == 0.65


def test_trainer_fit():
    """测试完整的训练流程 (2 epochs, mock数据)"""
    from src.training.trainer import Trainer
    from src.models.unet import UNet
    import tempfile

    model = UNet(
        encoder_name='efficientnet-b0',
        encoder_weights=None,
        classes=4
    )

    trainer = Trainer(
        model=model,
        device='cpu',
        num_classes=4,
        learning_rate=0.001
    )

    # 创建 mock 数据
    train_dataset = MockDataset(num_samples=6, img_size=(64, 64))
    val_dataset = MockDataset(num_samples=4, img_size=(64, 64))

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=2, shuffle=False
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=2, shuffle=False
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        # 训练 2 个 epochs
        history = trainer.fit(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=2,
            checkpoint_dir=tmpdir
        )

        # 验证历史记录
        assert len(history) == 2
        assert 'train_loss' in history[0]
        assert 'val_loss' in history[0]
        assert 'val_dice' in history[0]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
