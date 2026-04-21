"""
TrainerUNetPP regression tests.
"""

from pathlib import Path
import tempfile

import torch
from torch import nn


class TinySegModel(nn.Module):
    """Small model for fast trainer tests."""

    def __init__(self):
        super().__init__()
        self.net = nn.Conv2d(3, 4, kernel_size=1)

    def forward(self, x):
        return self.net(x)


class MockDataset:
    """Mock segmentation dataset."""

    def __init__(self, num_samples=4, img_size=(16, 16)):
        self.num_samples = num_samples
        self.img_size = img_size

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        image = torch.randn(3, *self.img_size)
        mask = torch.randint(0, 2, (4, *self.img_size)).float()
        return image, mask


def test_train_epoch_handles_exact_grad_accumulation_division():
    """batch 数恰好整除 grad_accumulation 时不应崩溃。"""
    from src.training.trainer_unetpp import TrainerUNetPP

    trainer = TrainerUNetPP(
        model=TinySegModel(),
        device='cpu',
        num_classes=4,
        grad_accumulation=2,
        use_amp=False,
        loss_config={'type': 'focal_dice', 'use_boundary': False},
    )

    train_loader = torch.utils.data.DataLoader(
        MockDataset(num_samples=4),
        batch_size=2,
        shuffle=False
    )

    metrics = trainer.train_epoch(train_loader)

    assert metrics['loss'] > 0
    assert 0 <= metrics['dice'] <= 1


def test_train_epoch_supports_dice_bce_baseline_style_loss():
    """UNet++ trainer 应支持当前主线 dice_bce 配置。"""
    from src.training.trainer_unetpp import TrainerUNetPP
    from src.training.losses import DiceBCELoss

    trainer = TrainerUNetPP(
        model=TinySegModel(),
        device='cpu',
        num_classes=4,
        grad_accumulation=2,
        use_amp=False,
        loss_config={
            'type': 'dice_bce',
            'dice_weight': 0.5,
            'bce_weight': 0.5,
            'pos_weights': [10.0, 50.0, 2.0, 8.0],
            'use_boundary': False,
        },
    )

    assert isinstance(trainer.criterion, DiceBCELoss)

    train_loader = torch.utils.data.DataLoader(
        MockDataset(num_samples=4),
        batch_size=2,
        shuffle=False
    )

    metrics = trainer.train_epoch(train_loader)

    assert metrics['loss'] > 0
    assert 0 <= metrics['dice'] <= 1


def test_trainer_unetpp_scheduler_uses_configured_total_epochs():
    """cosine scheduler 的 T_max 应与配置的总 epoch 对齐。"""
    from src.training.trainer_unetpp import TrainerUNetPP

    trainer = TrainerUNetPP(
        model=TinySegModel(),
        device='cpu',
        num_classes=4,
        grad_accumulation=1,
        use_amp=False,
        total_epochs=80,
        scheduler_name='cosine',
        loss_config={'type': 'dice_bce', 'use_boundary': False},
    )

    assert trainer.scheduler.state_dict()['T_max'] == 80


def test_checkpoint_roundtrip_preserves_patience_counter():
    """断点恢复时应保留早停状态。"""
    from src.training.trainer_unetpp import TrainerUNetPP

    trainer = TrainerUNetPP(
        model=TinySegModel(),
        device='cpu',
        num_classes=4,
        grad_accumulation=1,
        use_amp=False,
        loss_config={'type': 'focal_dice', 'use_boundary': False},
    )
    trainer.epoch = 3
    trainer.best_dice = 0.7
    trainer.patience_counter = 4

    with tempfile.TemporaryDirectory() as tmpdir:
        checkpoint_path = Path(tmpdir) / "trainer_unetpp.pth"
        trainer.save_checkpoint(checkpoint_path)

        restored = TrainerUNetPP(
            model=TinySegModel(),
            device='cpu',
            num_classes=4,
            grad_accumulation=1,
            use_amp=False,
            loss_config={'type': 'focal_dice', 'use_boundary': False},
        )
        restored.load_checkpoint(checkpoint_path)

        assert restored.epoch == 3
        assert restored.best_dice == 0.7
        assert restored.patience_counter == 4


def test_checkpoint_roundtrip_preserves_config_metadata():
    """checkpoint 应嵌入 config，便于后续恢复和导出 TorchScript。"""
    from src.training.trainer_unetpp import TrainerUNetPP

    checkpoint_config = {
        'model': {
            'name': 'unetplusplus',
            'encoder': 'efficientnet-b4',
            'in_channels': 3,
            'classes': 4,
            'activation': None,
        },
        'loss': {
            'type': 'dice_bce',
        },
    }

    trainer = TrainerUNetPP(
        model=TinySegModel(),
        device='cpu',
        num_classes=4,
        grad_accumulation=1,
        use_amp=False,
        loss_config={'type': 'focal_dice', 'use_boundary': False},
        checkpoint_config=checkpoint_config,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        checkpoint_path = Path(tmpdir) / "trainer_unetpp_with_config.pth"
        trainer.save_checkpoint(checkpoint_path)

        raw_checkpoint = torch.load(checkpoint_path, map_location='cpu')
        assert raw_checkpoint['config'] == checkpoint_config

        restored = TrainerUNetPP(
            model=TinySegModel(),
            device='cpu',
            num_classes=4,
            grad_accumulation=1,
            use_amp=False,
            loss_config={'type': 'focal_dice', 'use_boundary': False},
        )
        restored.load_checkpoint(checkpoint_path)

        assert restored.checkpoint_config == checkpoint_config


def test_load_model_weights_does_not_restore_training_state():
    """finetune 初始化应只加载模型权重，不继承旧训练状态。"""
    from src.training.trainer_unetpp import TrainerUNetPP

    trainer = TrainerUNetPP(
        model=TinySegModel(),
        device='cpu',
        num_classes=4,
        grad_accumulation=1,
        use_amp=False,
        loss_config={'type': 'focal_dice', 'use_boundary': False},
    )
    trainer.epoch = 7
    trainer.best_dice = 0.8
    trainer.patience_counter = 5
    trainer.history = [{'epoch': 7, 'val_dice': 0.8}]

    with torch.no_grad():
        for param in trainer.model.parameters():
            param.fill_(0.25)

    with tempfile.TemporaryDirectory() as tmpdir:
        checkpoint_path = Path(tmpdir) / "source_checkpoint.pth"
        trainer.save_checkpoint(checkpoint_path)

        finetune_trainer = TrainerUNetPP(
            model=TinySegModel(),
            device='cpu',
            num_classes=4,
            learning_rate=3e-5,
            grad_accumulation=1,
            use_amp=False,
            loss_config={'type': 'dice_bce', 'use_boundary': False},
        )
        original_lr = finetune_trainer.optimizer.param_groups[0]['lr']

        finetune_trainer.load_model_weights(checkpoint_path)

        assert finetune_trainer.epoch == 0
        assert finetune_trainer.best_dice == 0.0
        assert finetune_trainer.patience_counter == 0
        assert finetune_trainer.history == []
        assert finetune_trainer.optimizer.param_groups[0]['lr'] == original_lr

        for param in finetune_trainer.model.parameters():
            assert torch.allclose(param, torch.full_like(param, 0.25))


def test_train_unetpp_parser_rejects_resume_and_finetune_together():
    """resume 与 finetune-from 语义互斥，不能同时传入。"""
    from src.training.train_unetpp import build_arg_parser

    parser = build_arg_parser()

    try:
        parser.parse_args([
            '--resume', 'old_checkpoint.pth',
            '--finetune-from', 'source_checkpoint.pth',
        ])
    except SystemExit as exc:
        assert exc.code != 0
    else:
        raise AssertionError("Expected parser to reject --resume with --finetune-from")


def test_validate_returns_soft_dice_metrics():
    """validate() 应返回 soft_dice 和 soft_dice_per_class。"""
    from src.training.trainer_unetpp import TrainerUNetPP

    trainer = TrainerUNetPP(
        model=TinySegModel(),
        device='cpu',
        num_classes=4,
        grad_accumulation=1,
        use_amp=False,
        loss_config={'type': 'dice_bce', 'use_boundary': False},
    )

    val_loader = torch.utils.data.DataLoader(
        MockDataset(num_samples=4),
        batch_size=2,
        shuffle=False
    )

    metrics = trainer.validate(val_loader)

    # 验证全局 soft_dice 存在
    assert 'soft_dice' in metrics
    assert isinstance(metrics['soft_dice'], float)
    assert 0 <= metrics['soft_dice'] <= 1

    # 验证 per-class soft_dice 存在
    assert 'soft_dice_per_class' in metrics
    assert len(metrics['soft_dice_per_class']) == 4
    assert all(0 <= d <= 1 for d in metrics['soft_dice_per_class'])

    # 验证 mean_soft_dice 存在
    assert 'mean_soft_dice' in metrics
    assert isinstance(metrics['mean_soft_dice'], float)
    assert 0 <= metrics['mean_soft_dice'] <= 1


def test_soft_dice_is_not_simple_mean_of_per_class():
    """全局 soft_dice 不应简单地等于 per-class soft_dice 的平均值。

    这是关键测试：确保我们在计算"基线口径"的全局 soft_dice，
    而不是用 per-class 平均值来冒充。
    """
    from src.training.trainer_unetpp import TrainerUNetPP

    trainer = TrainerUNetPP(
        model=TinySegModel(),
        device='cpu',
        num_classes=4,
        grad_accumulation=1,
        use_amp=False,
        loss_config={'type': 'dice_bce', 'use_boundary': False},
    )

    val_loader = torch.utils.data.DataLoader(
        MockDataset(num_samples=8),
        batch_size=2,
        shuffle=False
    )

    metrics = trainer.validate(val_loader)

    # 计算 per-class 平均值
    mean_of_per_class = sum(metrics['soft_dice_per_class']) / 4

    # 全局 soft_dice 不应简单地等于 per-class 平均值
    # 允许微小差异（浮点精度），但不应完全相等
    assert abs(metrics['soft_dice'] - mean_of_per_class) > 1e-6, \
        f"全局 soft_dice ({metrics['soft_dice']:.6f}) 不应等于 per-class 平均值 ({mean_of_per_class:.6f})"

    # mean_soft_dice 应该等于 per-class 平均值
    assert abs(metrics['mean_soft_dice'] - mean_of_per_class) < 1e-6, \
        f"mean_soft_dice ({metrics['mean_soft_dice']:.6f}) 应等于 per-class 平均值 ({mean_of_per_class:.6f})"
