"""
Loss function regression tests for UNet++ training.
"""

import torch


def test_dice_bce_loss_matches_baseline_combined_loss():
    """UNet++ 的 dice_bce 应与基线 CombinedLoss 保持一致。"""
    from src.training.losses import DiceBCELoss
    from src.training.trainer import CombinedLoss

    pred = torch.randn(2, 4, 16, 16)
    target = torch.randint(0, 2, (2, 4, 16, 16)).float()

    baseline = CombinedLoss(device='cpu')
    unetpp = DiceBCELoss(
        dice_weight=0.5,
        bce_weight=0.5,
        pos_weights=[10.0, 50.0, 2.0, 8.0]
    )

    baseline_loss = baseline(pred, target)
    unetpp_loss = unetpp(pred, target)

    assert torch.allclose(unetpp_loss, baseline_loss, atol=1e-6)


def test_boundary_weighted_loss_supports_supported_losses():
    """边界加权应支持 focal、dice 和 focal+dice 三种实现。"""
    from src.training.losses import (
        BoundaryWeightedLoss,
        DiceLoss,
        FocalLoss,
        FocalDiceLoss,
    )

    pred = torch.randn(2, 4, 16, 16)
    target = torch.randint(0, 2, (2, 4, 16, 16)).float()

    for base_loss in (FocalLoss(), DiceLoss(), FocalDiceLoss()):
        loss = BoundaryWeightedLoss(base_loss)(pred, target)
        assert loss.item() > 0


def test_boundary_weighted_loss_rejects_unsupported_losses():
    """未知 loss 不应静默回退成 BCE。"""
    from src.training.losses import BoundaryWeightedLoss

    pred = torch.randn(1, 4, 8, 8)
    target = torch.randint(0, 2, (1, 4, 8, 8)).float()

    try:
        BoundaryWeightedLoss(torch.nn.MSELoss())(pred, target)
    except TypeError as exc:
        assert "does not support" in str(exc)
    else:
        raise AssertionError("Expected BoundaryWeightedLoss to reject unsupported losses")


def test_boundary_weighted_loss_rejects_dice_bce_until_explicitly_supported():
    """dice_bce 主线当前不应与 boundary 叠加。"""
    from src.training.losses import BoundaryWeightedLoss, DiceBCELoss

    pred = torch.randn(1, 4, 8, 8)
    target = torch.randint(0, 2, (1, 4, 8, 8)).float()

    try:
        BoundaryWeightedLoss(DiceBCELoss())(pred, target)
    except TypeError as exc:
        assert "does not support" in str(exc)
    else:
        raise AssertionError("Expected BoundaryWeightedLoss to reject DiceBCELoss")
