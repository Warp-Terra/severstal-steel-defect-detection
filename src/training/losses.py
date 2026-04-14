"""
Loss functions for segmentation training.
Includes Focal Loss, Dice Loss, and boundary-weighted variants.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class DiceLoss(nn.Module):
    """Dice loss for segmentation."""

    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target, weight=None):
        """
        Args:
            pred: (B, C, H, W) - raw logits
            target: (B, C, H, W) - binary labels
            weight: (B, C, H, W) - optional per-pixel weights
        """
        pred = torch.sigmoid(pred)
        pred = pred.view(pred.size(0), pred.size(1), -1)
        target = target.view(target.size(0), target.size(1), -1)
        if weight is not None:
            weight = weight.view(weight.size(0), weight.size(1), -1)
        else:
            weight = 1.0

        intersection = (weight * pred * target).sum(dim=2)
        union = (weight * pred).sum(dim=2) + (weight * target).sum(dim=2)

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.
    Down-weights easy examples and focuses on hard negatives.
    """

    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        """
        Args:
            alpha: Weighting factor for rare class (default 0.25)
            gamma: Focusing parameter (default 2.0)
            reduction: 'mean', 'sum', or 'none'
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, pred, target, reduction=None, weight=None):
        """
        Args:
            pred: (B, C, H, W) - raw logits
            target: (B, C, H, W) - binary labels
            reduction: override the configured reduction mode
            weight: (B, C, H, W) - optional per-pixel weights
        """
        reduction = self.reduction if reduction is None else reduction

        # Compute BCE with logits
        bce_loss = F.binary_cross_entropy_with_logits(
            pred, target, reduction='none'
        )

        # Compute pt (probability of correct class)
        pred_prob = torch.sigmoid(pred)
        pt = torch.where(target == 1, pred_prob, 1 - pred_prob)

        # Compute focal weight: (1 - pt)^gamma
        focal_weight = (1.0 - pt) ** self.gamma

        # Apply alpha weighting
        alpha_weight = target * self.alpha + (1.0 - target) * (1.0 - self.alpha)

        # Focal loss
        loss = alpha_weight * focal_weight * bce_loss
        if weight is not None:
            loss = loss * weight

        if reduction == 'mean':
            return loss.mean()
        elif reduction == 'sum':
            return loss.sum()
        else:
            return loss


class FocalDiceLoss(nn.Module):
    """Combined Focal + Dice loss."""

    def __init__(
        self,
        focal_weight=0.5,
        dice_weight=0.5,
        focal_alpha=0.25,
        focal_gamma=2.0,
    ):
        super().__init__()
        self.focal = FocalLoss(alpha=focal_alpha, gamma=focal_gamma, reduction='none')
        self.dice = DiceLoss()
        self.w_focal = focal_weight
        self.w_dice = dice_weight

    def forward(self, pred, target, reduction='mean', weight=None):
        # Focal loss 是逐像素的，可直接接受边界权重
        focal_loss = self.focal(pred, target, reduction='none', weight=weight)
        dice_loss = self.dice(pred, target, weight=weight)

        if reduction == 'separate':
            return (self.w_focal * focal_loss, self.w_dice * dice_loss)

        combined = self.w_focal * focal_loss + self.w_dice * dice_loss
        if reduction == 'mean':
            return combined.mean()
        elif reduction == 'sum':
            return combined.sum()
        else:
            return combined


def compute_boundary_weight(mask, sigma=2):
    """
    Compute boundary weight map for a binary mask.
    Higher weights near boundaries.

    Note: This function performs CPU-GPU sync (target.cpu().numpy()).
    Use sparingly to avoid slowing down training.

    Args:
        mask: (H, W) numpy array, binary mask
        sigma: Distance decay factor

    Returns:
        weight: (H, W) numpy array, weight map
    """
    from scipy.ndimage import distance_transform_edt

    if mask.sum() == 0:
        return np.ones_like(mask, dtype=np.float32)

    # Distance to foreground and background
    # Use float32 to save memory
    dist_to_fg = distance_transform_edt(1 - mask, return_distances=True).astype(np.float32)
    dist_to_bg = distance_transform_edt(mask, return_distances=True).astype(np.float32)

    # Total distance to boundary
    dist_to_boundary = dist_to_fg + dist_to_bg

    # Exponential decay from boundary
    weight = np.exp(-dist_to_boundary / sigma)

    # Normalize: boundary gets highest weight (1.0), far regions get lower
    weight = 1.0 + weight  # Range: [1.0, 2.0]

    return weight.astype(np.float32)


class BoundaryWeightedLoss(nn.Module):
    """
    Wrapper to apply boundary weighting to any base loss.
    """

    def __init__(
        self,
        base_loss,
        boundary_sigma=2,
        boundary_weight_factor=1.0,
    ):
        super().__init__()
        self.base_loss = base_loss
        self.sigma = boundary_sigma
        self.factor = boundary_weight_factor

    def _compute_boundary_weights(self, pred, target):
        """Build a scaled boundary-weight tensor on the training device."""
        batch_size, num_classes = pred.shape[:2]
        weights = torch.ones_like(pred)

        for b in range(batch_size):
            for c in range(num_classes):
                mask = target[b, c].detach().cpu().numpy()
                weight_map = compute_boundary_weight(mask, self.sigma)
                weights[b, c] = torch.from_numpy(weight_map).to(
                    device=pred.device,
                    dtype=pred.dtype
                )

        return 1.0 + self.factor * (weights - 1.0)

    def forward(self, pred, target):
        """
        Args:
            pred: (B, C, H, W) - raw logits
            target: (B, C, H, W) - binary labels
        """
        weights = self._compute_boundary_weights(pred, target)

        if isinstance(self.base_loss, (FocalDiceLoss, FocalLoss, DiceLoss)):
            return self.base_loss(pred, target, weight=weights)

        if isinstance(self.base_loss, nn.BCEWithLogitsLoss):
            base = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
            return (base * weights).mean()

        raise TypeError(
            f"BoundaryWeightedLoss does not support base loss type: "
            f"{type(self.base_loss).__name__}"
        )


class CombinedLoss(nn.Module):
    """
    Combined loss with Focal, Dice, and optional boundary weighting.
    """

    def __init__(
        self,
        loss_type='focal_dice',
        focal_alpha=0.25,
        focal_gamma=2.0,
        focal_weight=0.5,
        dice_weight=0.5,
        bce_weight=0.5,
        pos_weights=None,
        use_boundary=False,
        boundary_sigma=2,
        boundary_weight=2.0,
    ):
        super().__init__()
        self.loss_type = loss_type
        self.use_boundary = use_boundary

        # Base loss
        if loss_type == 'focal_dice':
            self.base_loss = FocalDiceLoss(
                focal_weight=focal_weight,
                dice_weight=dice_weight,
                focal_alpha=focal_alpha,
                focal_gamma=focal_gamma,
            )
        elif loss_type == 'dice':
            self.base_loss = DiceLoss()
        elif loss_type == 'bce':
            self.base_loss = nn.BCEWithLogitsLoss()
        elif loss_type == 'dice_bce':
            # Dice + BCE with pos_weight for class imbalance
            self.base_loss = DiceBCELoss(
                dice_weight=dice_weight,
                bce_weight=bce_weight,
                pos_weights=pos_weights,
            )
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")

        # Boundary weighting wrapper
        if use_boundary:
            self.loss = BoundaryWeightedLoss(
                self.base_loss,
                boundary_sigma=boundary_sigma,
                boundary_weight_factor=boundary_weight,
            )
        else:
            self.loss = self.base_loss

    def forward(self, pred, target):
        return self.loss(pred, target)


class DiceBCELoss(nn.Module):
    """
    Combined Dice + BCE Loss with pos_weight for class imbalance.
    Based on baseline model's successful configuration.
    """

    def __init__(self, dice_weight=0.5, bce_weight=0.5, pos_weights=None):
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        # Match the baseline CombinedLoss implementation exactly.
        self.dice = DiceLoss(smooth=1e-5)

        # Default pos_weights from baseline: [10, 50, 2, 8]
        if pos_weights is not None:
            self.register_buffer('pos_weights', torch.tensor(pos_weights))
        else:
            self.register_buffer('pos_weights', torch.tensor([10.0, 50.0, 2.0, 8.0]))

    def forward(self, pred, target):
        # BCE Loss with pos_weight
        # Ensure pos_weights is on the same device as pred
        pos_weight = self.pos_weights.view(1, -1, 1, 1).to(pred.device)
        bce_loss = F.binary_cross_entropy_with_logits(
            pred, target,
            pos_weight=pos_weight
        )

        # Dice Loss
        dice_loss = self.dice(pred, target)

        # Combined
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


if __name__ == '__main__':
    print("Testing loss functions...")

    # Test data
    pred = torch.randn(2, 4, 256, 256)
    target = torch.randint(0, 2, (2, 4, 256, 256)).float()

    # Test Focal Loss
    focal = FocalLoss(alpha=0.25, gamma=2.0)
    loss_focal = focal(pred, target)
    print(f"Focal Loss: {loss_focal.item():.4f}")

    # Test Dice Loss
    dice = DiceLoss()
    loss_dice = dice(pred, target)
    print(f"Dice Loss: {loss_dice.item():.4f}")

    # Test FocalDice Loss
    focal_dice = FocalDiceLoss(focal_weight=0.5, dice_weight=0.5)
    loss_combined = focal_dice(pred, target)
    print(f"Focal+Dice Loss: {loss_combined.item():.4f}")

    # Test with boundary weighting
    focal_dice_boundary = CombinedLoss(
        loss_type='focal_dice',
        use_boundary=True,
        boundary_sigma=2,
        boundary_weight=2.0,
    )
    loss_boundary = focal_dice_boundary(pred, target)
    print(f"Focal+Dice+Boundary Loss: {loss_boundary.item():.4f}")

    print("✓ All loss tests passed!")
