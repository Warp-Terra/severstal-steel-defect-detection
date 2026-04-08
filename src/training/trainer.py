"""
训练器模块
支持模型训练、验证、检查点保存
针对 Jetson 优化，支持混合精度
"""

import os
import time
from pathlib import Path
from typing import Dict, Any, Optional, List
import json

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm


class Trainer:
    """
    模型训练器

    Args:
        model: 模型实例
        device: 训练设备 ('cuda' 或 'cpu')
        num_classes: 类别数
        learning_rate: 学习率
        weight_decay: 权重衰减
        grad_accumulation: 梯度累积步数
        use_amp: 是否使用混合精度
    """

    def __init__(
        self,
        model: nn.Module,
        device: str = 'cpu',
        num_classes: int = 4,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-4,
        grad_accumulation: int = 1,
        use_amp: bool = False
    ):
        self.model = model.to(device)
        self.device = device
        self.num_classes = num_classes
        self.grad_accumulation = grad_accumulation
        self.use_amp = use_amp and device == 'cuda'

        # 优化器
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        # 损失函数
        self.criterion = self._create_criterion()

        # 学习率调度器
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=50,
            eta_min=1e-6
        )

        # 混合精度
        if self.use_amp:
            self.scaler = torch.cuda.amp.GradScaler()
        else:
            self.scaler = None

        # 训练状态
        self.epoch = 0
        self.best_dice = 0.0
        self.history: List[Dict[str, float]] = []

    def _create_criterion(self):
        """创建损失函数 (Dice + BCE，带类别权重)"""
        return CombinedLoss(
            dice_weight=0.5,
            bce_weight=0.5,
            num_classes=self.num_classes,
            device=self.device
        )

    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """
        训练一个 epoch

        Returns:
            训练指标字典
        """
        self.model.train()
        total_loss = 0.0
        total_dice = 0.0
        num_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {self.epoch} [Train]")

        for batch_idx, (images, masks) in enumerate(pbar):
            images = images.to(self.device)
            masks = masks.to(self.device)

            # 前向传播
            if self.use_amp:
                with torch.cuda.amp.autocast():
                    outputs = self.model(images)
                    loss = self.criterion(outputs, masks)
                    loss = loss / self.grad_accumulation
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, masks)
                loss = loss / self.grad_accumulation

            # 反向传播
            if self.use_amp:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            # 梯度累积
            if (batch_idx + 1) % self.grad_accumulation == 0:
                if self.use_amp:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                self.optimizer.zero_grad()

            # 计算指标
            with torch.no_grad():
                dice = calculate_dice(outputs, masks)
                total_loss += loss.item() * self.grad_accumulation
                total_dice += dice
                num_batches += 1

            # 更新进度条
            pbar.set_postfix({
                'loss': f"{loss.item() * self.grad_accumulation:.4f}",
                'dice': f"{dice:.4f}"
            })

        # 更新学习率
        self.scheduler.step()

        return {
            'loss': total_loss / num_batches,
            'dice': total_dice / num_batches
        }

    def validate(self, val_loader: DataLoader) -> Dict[str, Any]:
        """
        验证

        Returns:
            验证指标字典
        """
        self.model.eval()
        total_loss = 0.0
        total_dice = 0.0
        dice_per_class = torch.zeros(self.num_classes, device=self.device)
        num_batches = 0

        with torch.no_grad():
            pbar = tqdm(val_loader, desc=f"Epoch {self.epoch} [Val]")

            for images, masks in pbar:
                images = images.to(self.device)
                masks = masks.to(self.device)

                # 前向传播
                outputs = self.model(images)
                loss = self.criterion(outputs, masks)

                # 计算指标
                dice = calculate_dice(outputs, masks)
                dice_class = calculate_dice_per_class(outputs, masks)

                total_loss += loss.item()
                total_dice += dice
                dice_per_class += dice_class
                num_batches += 1

                pbar.set_postfix({
                    'loss': f"{loss.item():.4f}",
                    'dice': f"{dice:.4f}"
                })

        return {
            'loss': total_loss / num_batches,
            'dice': total_dice / num_batches,
            'dice_per_class': (dice_per_class / num_batches).tolist()
        }

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int,
        checkpoint_dir: str,
        early_stopping_patience: int = 10
    ) -> List[Dict[str, float]]:
        """
        完整训练流程

        Args:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            epochs: 训练轮数
            checkpoint_dir: 检查点保存目录
            early_stopping_patience: 早停耐心值

        Returns:
            训练历史记录
        """
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        patience_counter = 0

        for epoch in range(epochs):
            self.epoch = epoch + 1
            print(f"\n{'='*60}")
            print(f"Epoch {self.epoch}/{epochs}")
            print(f"{'='*60}")

            # 训练
            train_metrics = self.train_epoch(train_loader)

            # 验证
            val_metrics = self.validate(val_loader)

            # 记录历史
            epoch_history = {
                'epoch': self.epoch,
                'train_loss': train_metrics['loss'],
                'train_dice': train_metrics['dice'],
                'val_loss': val_metrics['loss'],
                'val_dice': val_metrics['dice'],
                'val_dice_per_class': val_metrics['dice_per_class'],
                'learning_rate': self.optimizer.param_groups[0]['lr']
            }
            self.history.append(epoch_history)

            # 打印结果
            print(f"\n训练 - Loss: {train_metrics['loss']:.4f}, Dice: {train_metrics['dice']:.4f}")
            print(f"验证 - Loss: {val_metrics['loss']:.4f}, Dice: {val_metrics['dice']:.4f}")
            print(f"各类别 Dice: {val_metrics['dice_per_class']}")

            # 保存检查点
            is_best = val_metrics['dice'] > self.best_dice
            if is_best:
                self.best_dice = val_metrics['dice']
                patience_counter = 0
                print(f"🎉 新的最佳模型! Dice: {self.best_dice:.4f}")
            else:
                patience_counter += 1

            checkpoint_path = checkpoint_dir / f"checkpoint_epoch_{self.epoch}.pth"
            self.save_checkpoint(checkpoint_path, is_best=is_best)

            # 早停
            if patience_counter >= early_stopping_patience:
                print(f"\n⏹️ 早停触发 ( patience={early_stopping_patience} )")
                break

        # 保存训练历史
        history_path = checkpoint_dir / 'training_history.json'
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)

        return self.history

    def save_checkpoint(self, path: Path, is_best: bool = False):
        """保存检查点"""
        checkpoint = {
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_dice': self.best_dice,
            'history': self.history
        }

        if self.scaler is not None:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()

        torch.save(checkpoint, path)

        if is_best:
            best_path = path.parent / 'best_model.pth'
            torch.save(checkpoint, best_path)

    def load_checkpoint(self, path: Path):
        """加载检查点"""
        checkpoint = torch.load(path, map_location=self.device)

        self.epoch = checkpoint['epoch']
        self.best_dice = checkpoint['best_dice']
        self.history = checkpoint['history']

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        if 'scaler_state_dict' in checkpoint and self.scaler is not None:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])

        print(f"✅ 检查点加载成功: Epoch {self.epoch}, Best Dice: {self.best_dice:.4f}")


class CombinedLoss(nn.Module):
    """
    组合损失函数: Dice + BCE (支持类别权重)
    """

    def __init__(self, dice_weight: float = 0.5, bce_weight: float = 0.5,
                 num_classes: int = 4, device: str = 'cpu'):
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight

        # 类别权重: 根据训练集样本数反比设置
        # Class 1: ~10%, Class 2: ~3.5%, Class 3: ~72.6%, Class 4: ~13%
        # 给予少数类更高权重
        class_weights = torch.tensor([2.0, 5.0, 0.5, 2.5], device=device)
        self.register_buffer('class_weights', class_weights)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # BCE Loss (带类别权重)
        bce_loss = F.binary_cross_entropy_with_logits(
            pred, target, weight=self.class_weights.view(1, -1, 1, 1)
        )

        # Dice Loss
        pred_prob = torch.sigmoid(pred)
        dice_loss = self._dice_loss(pred_prob, target)

        return self.dice_weight * dice_loss + self.bce_weight * bce_loss

    def _dice_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        smooth = 1e-5

        pred_flat = pred.view(pred.size(0), pred.size(1), -1)
        target_flat = target.view(target.size(0), target.size(1), -1)

        intersection = (pred_flat * target_flat).sum(dim=2)
        union = pred_flat.sum(dim=2) + target_flat.sum(dim=2)

        dice = (2.0 * intersection + smooth) / (union + smooth)
        return 1 - dice.mean()


def calculate_dice(pred: torch.Tensor, target: torch.Tensor) -> float:
    """计算 Dice 系数"""
    pred = (torch.sigmoid(pred) > 0.5).float()

    smooth = 1e-5
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum()

    dice = (2.0 * intersection + smooth) / (union + smooth)
    return dice.item()


def calculate_dice_per_class(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """计算每个类别的 Dice 系数"""
    pred = (torch.sigmoid(pred) > 0.5).float()

    smooth = 1e-5
    num_classes = pred.size(1)
    dice_per_class = torch.zeros(num_classes, device=pred.device)

    for c in range(num_classes):
        pred_c = pred[:, c]
        target_c = target[:, c]

        intersection = (pred_c * target_c).sum()
        union = pred_c.sum() + target_c.sum()

        dice = (2.0 * intersection + smooth) / (union + smooth)
        dice_per_class[c] = dice

    return dice_per_class
