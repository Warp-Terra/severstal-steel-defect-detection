"""
U-Net 模型实现
使用 segmentation-models-pytorch 作为基础
支持多种轻量级 backbone (适合 Jetson)
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, Any


import segmentation_models_pytorch as smp


class UNet(nn.Module):
    """
    U-Net 分割模型

    Args:
        encoder_name: 编码器名称，如 'efficientnet-b0', 'mobilenet_v2'
        encoder_weights: 预训练权重，如 'imagenet' 或 None
        in_channels: 输入通道数，默认为 3 (RGB)
        classes: 输出类别数，默认为 4 (Severstal 缺陷类别)
        activation: 输出激活函数，如 'sigmoid' 或 None
        freeze_encoder: 是否冻结编码器参数
    """

    def __init__(
        self,
        encoder_name: str = "efficientnet-b0",
        encoder_weights: Optional[str] = "imagenet",
        in_channels: int = 3,
        classes: int = 4,
        activation: Optional[str] = None,
        freeze_encoder: bool = False,
        **kwargs
    ):
        super().__init__()

        self.encoder_name = encoder_name
        self.num_classes = classes
        self.in_channels = in_channels

        # 创建 U-Net 模型
        self.model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
            activation=activation,
            **kwargs
        )

        # 冻结编码器 (如果需要)
        if freeze_encoder:
            self._freeze_encoder()

    def _freeze_encoder(self):
        """冻结编码器参数"""
        for param in self.model.encoder.parameters():
            param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入张量，形状 (B, C, H, W)

        Returns:
            输出张量，形状 (B, num_classes, H, W)
        """
        return self.model(x)

    @property
    def encoder(self):
        """Expose the wrapped encoder for compatibility with existing tests/utilities."""
        return self.model.encoder

    def get_info(self) -> Dict[str, Any]:
        """
        获取模型信息

        Returns:
            包含模型信息的字典
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        return {
            "encoder_name": self.encoder_name,
            "num_classes": self.num_classes,
            "in_channels": self.in_channels,
            "total_params": total_params,
            "trainable_params": trainable_params,
            "frozen_params": total_params - trainable_params,
        }

    def unfreeze_encoder(self):
        """解冻编码器参数"""
        for param in self.model.encoder.parameters():
            param.requires_grad = True


class UNetPlusPlus(nn.Module):
    """
    U-Net++ 模型 (更深的跳跃连接)
    适合需要更高精度的场景
    """

    def __init__(
        self,
        encoder_name: str = "efficientnet-b0",
        encoder_weights: Optional[str] = "imagenet",
        in_channels: int = 3,
        classes: int = 4,
        activation: Optional[str] = None,
        freeze_encoder: bool = False,
        **kwargs
    ):
        super().__init__()

        self.encoder_name = encoder_name
        self.num_classes = classes
        self.in_channels = in_channels

        # 创建 U-Net++ 模型
        self.model = smp.UnetPlusPlus(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
            activation=activation,
            **kwargs
        )

        if freeze_encoder:
            self._freeze_encoder()

    def _freeze_encoder(self):
        """冻结编码器参数"""
        for param in self.model.encoder.parameters():
            param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    @property
    def encoder(self):
        """Expose the wrapped encoder for compatibility with existing tests/utilities."""
        return self.model.encoder

    def get_info(self) -> Dict[str, Any]:
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        return {
            "encoder_name": self.encoder_name,
            "num_classes": self.num_classes,
            "in_channels": self.in_channels,
            "total_params": total_params,
            "trainable_params": trainable_params,
            "frozen_params": total_params - trainable_params,
        }


def create_model(
    model_name: str = "unet",
    encoder_name: str = "efficientnet-b0",
    num_classes: int = 4,
    **kwargs
) -> nn.Module:
    """
    工厂函数：创建模型

    Args:
        model_name: 'unet' 或 'unetplusplus'
        encoder_name: 编码器名称
        num_classes: 类别数
        **kwargs: 其他参数

    Returns:
        模型实例
    """
    if model_name.lower() == "unet":
        return UNet(
            encoder_name=encoder_name,
            classes=num_classes,
            **kwargs
        )
    elif model_name.lower() in ["unetplusplus", "unet++"]:
        return UNetPlusPlus(
            encoder_name=encoder_name,
            classes=num_classes,
            **kwargs
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")


# 预定义配置 (适合 Jetson)
MODEL_CONFIGS = {
    "unet_efficientnet_b0": {
        "model_name": "unet",
        "encoder_name": "efficientnet-b0",
        "description": "轻量级U-Net，平衡速度和精度"
    },
    "unet_mobilenet_v2": {
        "model_name": "unet",
        "encoder_name": "mobilenet_v2",
        "description": "超轻量级U-Net，适合实时推理"
    },
    "unet_resnet18": {
        "model_name": "unet",
        "encoder_name": "resnet18",
        "description": "标准U-Net，ResNet18骨干"
    },
    "unetplusplus_efficientnet_b0": {
        "model_name": "unetplusplus",
        "encoder_name": "efficientnet-b0",
        "description": "高精度U-Net++"
    },
}


def list_available_models():
    """列出可用的预定义模型配置"""
    print("可用的模型配置:")
    for name, config in MODEL_CONFIGS.items():
        print(f"  {name}: {config['description']}")


if __name__ == "__main__":
    # 测试模型
    print("测试 U-Net 模型...")

    # 测试标准 U-Net
    model = UNet(
        encoder_name="efficientnet-b0",
        encoder_weights=None,
        classes=4,
        activation="sigmoid"
    )

    info = model.get_info()
    print(f"\n模型信息:")
    for key, value in info.items():
        print(f"  {key}: {value:,}" if isinstance(value, int) else f"  {key}: {value}")

    # 测试前向传播
    x = torch.randn(2, 3, 256, 1600)
    with torch.no_grad():
        output = model(x)
    print(f"\n输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")
    print(f"输出范围: [{output.min():.3f}, {output.max():.3f}]")

    print("\n✅ 所有测试通过!")
