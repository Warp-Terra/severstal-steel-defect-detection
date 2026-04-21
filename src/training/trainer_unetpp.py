"""
UNet++ 模型训练器
支持 Focal Loss、Dice Loss、边界加权
保持与旧 Trainer 类似的接口
"""

from pathlib import Path
from typing import Dict, Any, Optional, List
import json
import copy

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from .losses import (
    DiceLoss, FocalLoss, FocalDiceLoss,
    BoundaryWeightedLoss
)


class TrainerUNetPP:
    """
    UNet++ 模型训练器

    Args:
        model: 模型实例
        device: 训练设备 ('cuda' 或 'cpu')
        num_classes: 类别数
        learning_rate: 学习率
        weight_decay: 权重衰减
        grad_accumulation: 梯度累积步数
        use_amp: 是否使用混合精度
        loss_config: 损失函数配置
    """

    def __init__(
        self,
        model: nn.Module,
        device: str = 'cpu',
        num_classes: int = 4,
        learning_rate: float = 2e-4,
        weight_decay: float = 1e-4,
        grad_accumulation: int = 8,
        use_amp: bool = False,
        total_epochs: int = 50,
        scheduler_name: str = 'cosine',
        scheduler_eta_min: float = 1e-6,
        loss_config: Optional[Dict] = None,
        checkpoint_config: Optional[Dict[str, Any]] = None,
    ):
        self.model = model.to(device)
        self.device = device
        self.num_classes = num_classes
        self.grad_accumulation = grad_accumulation
        self.use_amp = use_amp and device == 'cuda'
        self.checkpoint_config = copy.deepcopy(checkpoint_config)

        # 优化器
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        # 损失函数配置
        if loss_config is None:
            loss_config = {
                'type': 'focal_dice',
                'focal_alpha': 0.25,
                'focal_gamma': 2.0,
                'focal_weight': 0.5,
                'dice_weight': 0.5,
                'use_boundary': False,
            }

        self.criterion = self._create_criterion(loss_config)

        # 学习率调度器
        self.scheduler = self._create_scheduler(
            scheduler_name=scheduler_name,
            total_epochs=total_epochs,
            eta_min=scheduler_eta_min,
        )

        # 混合精度
        if self.use_amp:
            self.scaler = torch.cuda.amp.GradScaler()
        else:
            self.scaler = None

        # 训练状态
        self.epoch = 0
        self.best_dice = 0.0
        self.patience_counter = 0
        self.history: List[Dict[str, float]] = []

    def _create_scheduler(
        self,
        scheduler_name: str,
        total_epochs: int,
        eta_min: float,
    ):
        """创建学习率调度器。"""
        scheduler_name = (scheduler_name or 'cosine').lower()
        total_epochs = max(int(total_epochs), 1)
        eta_min = float(eta_min)

        if scheduler_name == 'cosine':
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=total_epochs,
                eta_min=eta_min
            )

        if scheduler_name in ('none', 'constant'):
            return optim.lr_scheduler.LambdaLR(
                self.optimizer,
                lr_lambda=lambda epoch: 1.0
            )

        raise ValueError(f"Unsupported scheduler: {scheduler_name}")

    def _create_criterion(self, config: Dict):
        """创建损失函数"""
        loss_type = config.get('type', 'focal_dice')

        if loss_type == 'focal_dice':
            base_loss = FocalDiceLoss(
                focal_weight=config.get('focal_weight', 0.5),
                dice_weight=config.get('dice_weight', 0.5),
                focal_alpha=config.get('focal_alpha', 0.25),
                focal_gamma=config.get('focal_gamma', 2.0),
            )
        elif loss_type == 'dice':
            base_loss = DiceLoss()
        elif loss_type == 'focal':
            base_loss = FocalLoss(
                alpha=config.get('focal_alpha', 0.25),
                gamma=config.get('focal_gamma', 2.0),
            )
        elif loss_type == 'dice_bce':
            # Dice + BCE with pos_weight (baseline approach)
            from .losses import DiceBCELoss
            base_loss = DiceBCELoss(
                dice_weight=config.get('dice_weight', 0.5),
                bce_weight=config.get('bce_weight', 0.5),
                pos_weights=config.get('pos_weights', [10.0, 50.0, 2.0, 8.0]),
            )
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")

        # 应用边界加权
        if config.get('use_boundary', False):
            return BoundaryWeightedLoss(
                base_loss,
                boundary_sigma=config.get('boundary_sigma', 2),
                boundary_weight_factor=config.get('boundary_weight', 2.0),
            )

        return base_loss

    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """训练一个 epoch"""
        self.model.train()
        total_loss = 0.0
        total_dice = 0.0
        num_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {self.epoch} [Train]")
        self.optimizer.zero_grad()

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
            should_step = (
                (batch_idx + 1) % self.grad_accumulation == 0 or
                (batch_idx + 1) == len(train_loader)
            )
            if should_step:
                if self.use_amp:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                self.optimizer.zero_grad()

            # 计算指标
            with torch.no_grad():
                dice = self._calculate_dice(outputs, masks)
                total_loss += loss.item() * self.grad_accumulation
                total_dice += dice
                num_batches += 1

            # 更新进度条
            pbar.set_postfix({
                'loss': f"{loss.item() * self.grad_accumulation:.4f}",
                'dice': f"{dice:.4f}"
            })

        # 更新学习率
        if self.scheduler is not None:
            self.scheduler.step()

        return {
            'loss': total_loss / num_batches,
            'dice': total_dice / num_batches
        }

    def validate(self, val_loader: DataLoader) -> Dict[str, Any]:
        """验证"""
        self.model.eval()
        total_loss = 0.0

        # Hard Dice (阈值 0.5): 全局累计
        total_hard_intersection = torch.tensor(0.0, device=self.device)
        total_hard_union = torch.tensor(0.0, device=self.device)

        # Soft Dice (概率值): 全局累计 (基线口径)
        total_soft_intersection = torch.tensor(0.0, device=self.device)
        total_soft_union = torch.tensor(0.0, device=self.device)

        # Per-class Hard Dice
        intersection_per_class = torch.zeros(self.num_classes, device=self.device)
        union_per_class = torch.zeros(self.num_classes, device=self.device)

        # Per-class Soft Dice (诊断用)
        soft_intersection_per_class = torch.zeros(self.num_classes, device=self.device)
        soft_union_per_class = torch.zeros(self.num_classes, device=self.device)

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
                pred_prob = torch.sigmoid(outputs)
                pred_hard = (pred_prob > 0.5).float()

                # 全局累计 (基线口径)
                total_hard_intersection += (pred_hard * masks).sum()
                total_hard_union += pred_hard.sum() + masks.sum()
                total_soft_intersection += (pred_prob * masks).sum()
                total_soft_union += pred_prob.sum() + masks.sum()

                # Per-class 累计 (诊断用)
                for c in range(self.num_classes):
                    pred_c = pred_hard[:, c]
                    target_c = masks[:, c]
                    pred_prob_c = pred_prob[:, c]

                    intersection_per_class[c] += (pred_c * target_c).sum()
                    union_per_class[c] += pred_c.sum() + target_c.sum()
                    soft_intersection_per_class[c] += (pred_prob_c * target_c).sum()
                    soft_union_per_class[c] += pred_prob_c.sum() + target_c.sum()

                total_loss += loss.item()
                num_batches += 1

                pbar.set_postfix({
                    'loss': f"{loss.item():.4f}"
                })

        # 计算 Dice
        smooth = 1e-5

        # 全局 Hard Dice (基线口径)
        # 与基线模型对齐：union == 0 时返回 0.0
        dice = 0.0
        if total_hard_union.item() > 0:
            dice = ((2.0 * total_hard_intersection + smooth) / (total_hard_union + smooth)).item()

        # 全局 Soft Dice (基线口径)
        # 与基线模型对齐：union == 0 时返回 0.0
        soft_dice = 0.0
        if total_soft_union.item() > 0:
            soft_dice = ((2.0 * total_soft_intersection + smooth) / (total_soft_union + smooth)).item()

        # Per-class Hard Dice
        dice_per_class = torch.zeros(self.num_classes, device=self.device)
        for c in range(self.num_classes):
            if union_per_class[c] > 0:
                dice_per_class[c] = (2.0 * intersection_per_class[c] + smooth) / (union_per_class[c] + smooth)
            else:
                dice_per_class[c] = 0.0

        # Per-class Soft Dice (诊断用)
        soft_dice_per_class = torch.zeros(self.num_classes, device=self.device)
        for c in range(self.num_classes):
            if soft_union_per_class[c] > 0:
                soft_dice_per_class[c] = (2.0 * soft_intersection_per_class[c] + smooth) / (soft_union_per_class[c] + smooth)
            else:
                soft_dice_per_class[c] = 0.0

        # Per-class 平均值 (诊断用，不等同于全局 soft_dice)
        mean_soft_dice = soft_dice_per_class.mean().item()

        return {
            'loss': total_loss / num_batches,
            'dice': dice,                          # 全局 Hard Dice (基线口径)
            'soft_dice': soft_dice,                # 全局 Soft Dice (基线口径)
            'mean_soft_dice': mean_soft_dice,      # Per-class Soft Dice 平均值 (诊断用)
            'dice_per_class': dice_per_class.tolist(),
            'soft_dice_per_class': soft_dice_per_class.tolist()
        }

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int,
        checkpoint_dir: str,
        early_stopping_patience: int = 10,
        start_epoch: int = 0,
        patience_counter: int = 0,
    ) -> List[Dict[str, float]]:
        """完整训练流程"""
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # 如果指定了start_epoch，说明是续训
        start_epoch = max(start_epoch, self.epoch)
        patience_counter = max(patience_counter, self.patience_counter)

        for epoch in range(start_epoch, epochs):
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
                'val_dice': val_metrics['dice'],                    # 全局 Hard Dice (基线口径)
                'val_soft_dice': val_metrics['soft_dice'],          # 全局 Soft Dice (基线口径)
                'val_mean_soft_dice': val_metrics['mean_soft_dice'], # Per-class Soft Dice 平均值
                'val_dice_per_class': val_metrics['dice_per_class'],
                'val_soft_dice_per_class': val_metrics['soft_dice_per_class'],
                'learning_rate': self.optimizer.param_groups[0]['lr']
            }
            self.history.append(epoch_history)

            # 打印结果
            print(f"\n训练 - Loss: {train_metrics['loss']:.4f}, Dice: {train_metrics['dice']:.4f}")
            print(f"验证 - Loss: {val_metrics['loss']:.4f}, Hard Dice: {val_metrics['dice']:.4f}, Soft Dice (global): {val_metrics['soft_dice']:.4f}, Mean Soft Dice: {val_metrics['mean_soft_dice']:.4f}")
            print(f"各类别 Hard Dice: {[f'{d:.4f}' for d in val_metrics['dice_per_class']]}")
            print(f"各类别 Soft Dice: {[f'{d:.4f}' for d in val_metrics['soft_dice_per_class']]}")

            # 保存检查点
            is_best = val_metrics['dice'] > self.best_dice
            if is_best:
                self.best_dice = val_metrics['dice']
                patience_counter = 0
                self.patience_counter = 0
                print(f"🎉 新的最佳模型! Dice: {self.best_dice:.4f}")
            else:
                patience_counter += 1
                self.patience_counter = patience_counter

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
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler is not None else None,
            'best_dice': self.best_dice,
            'patience_counter': self.patience_counter,
            'history': self.history
        }

        if self.checkpoint_config is not None:
            checkpoint['config'] = copy.deepcopy(self.checkpoint_config)

        if self.scaler is not None:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()

        torch.save(checkpoint, path)

        if is_best:
            best_path = path.parent / 'best_model.pth'
            torch.save(checkpoint, best_path)
            print(f"  💾 最佳模型已保存: {best_path}")

    def load_checkpoint(self, path: Path):
        """加载检查点"""
        checkpoint = torch.load(path, map_location=self.device)

        self.epoch = checkpoint['epoch']
        self.best_dice = checkpoint['best_dice']
        self.patience_counter = checkpoint.get('patience_counter', 0)
        self.history = checkpoint['history']
        self.checkpoint_config = copy.deepcopy(checkpoint.get('config', self.checkpoint_config))

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler_state = checkpoint.get('scheduler_state_dict')
        if self.scheduler is not None and scheduler_state is not None:
            self.scheduler.load_state_dict(scheduler_state)

        if 'scaler_state_dict' in checkpoint and self.scaler is not None:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])

        print(f"✅ 检查点加载成功: Epoch {self.epoch}, Best Dice: {self.best_dice:.4f}")

    def load_model_weights(self, path: Path, strict: bool = True):
        """仅加载模型权重，用于新实验的微调初始化。"""
        checkpoint = torch.load(path, map_location=self.device)
        state_dict = checkpoint.get('model_state_dict', checkpoint)
        load_result = self.model.load_state_dict(state_dict, strict=strict)
        print(f"✅ 模型权重加载成功: {path}")
        return load_result

    def _calculate_dice(self, pred: torch.Tensor, target: torch.Tensor) -> float:
        """计算 Dice 系数"""
        smooth = 1e-5
        pred = torch.sigmoid(pred)
        pred = (pred > 0.5).float()

        intersection = (pred * target).sum()
        union = pred.sum() + target.sum()

        if union == 0:
            return 0.0

        dice = (2.0 * intersection + smooth) / (union + smooth)
        return dice.item()
