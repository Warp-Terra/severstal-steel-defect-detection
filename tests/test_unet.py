"""
U-Net 模型单元测试
TDD: 先写测试，后实现代码
"""

import pytest
import torch
import numpy as np


def test_unet_import():
    """测试 U-Net 模块可以导入"""
    from src.models.unet import UNet
    assert True


def test_unet_initialization():
    """测试 U-Net 可以初始化"""
    from src.models.unet import UNet

    model = UNet(
        encoder_name="efficientnet-b0",
        encoder_weights=None,  # 测试时不加载预训练权重
        in_channels=3,
        classes=4
    )
    assert model is not None


def test_unet_forward_pass():
    """测试 U-Net 前向传播"""
    from src.models.unet import UNet

    model = UNet(
        encoder_name="efficientnet-b0",
        encoder_weights=None,
        in_channels=3,
        classes=4
    )
    model.eval()

    # 创建测试输入 (batch=2, channels=3, height=256, width=1600)
    x = torch.randn(2, 3, 256, 1600)

    # 前向传播
    with torch.no_grad():
        output = model(x)

    # 验证输出形状
    assert output.shape == (2, 4, 256, 1600), f"Expected (2, 4, 256, 1600), got {output.shape}"


def test_unet_output_range():
    """测试 U-Net 输出值范围 (使用 sigmoid 激活)"""
    from src.models.unet import UNet

    model = UNet(
        encoder_name="efficientnet-b0",
        encoder_weights=None,
        in_channels=3,
        classes=4,
        activation="sigmoid"
    )
    model.eval()

    x = torch.randn(1, 3, 256, 1600)

    with torch.no_grad():
        output = model(x)

    # 验证输出在 [0, 1] 范围内
    assert output.min() >= 0.0, f"Min value {output.min()} < 0"
    assert output.max() <= 1.0, f"Max value {output.max()} > 1"


def test_unet_different_batch_sizes():
    """测试 U-Net 支持不同 batch size"""
    from src.models.unet import UNet

    model = UNet(
        encoder_name="efficientnet-b0",
        encoder_weights=None,
        in_channels=3,
        classes=4
    )
    model.eval()

    for batch_size in [1, 2, 4]:
        x = torch.randn(batch_size, 3, 256, 1600)
        with torch.no_grad():
            output = model(x)
        assert output.shape == (batch_size, 4, 256, 1600)


def test_unet_encoder_freezing():
    """测试 U-Net 可以冻结 encoder"""
    from src.models.unet import UNet

    model = UNet(
        encoder_name="efficientnet-b0",
        encoder_weights=None,
        in_channels=3,
        classes=4,
        freeze_encoder=True
    )

    # 检查 encoder 参数是否被冻结
    encoder_params_frozen = all(
        not param.requires_grad
        for param in model.encoder.parameters()
    )
    assert encoder_params_frozen, "Encoder parameters should be frozen"


def test_unet_get_model_info():
    """测试可以获取模型信息"""
    from src.models.unet import UNet

    model = UNet(
        encoder_name="efficientnet-b0",
        encoder_weights=None,
        in_channels=3,
        classes=4
    )

    info = model.get_info()
    assert "encoder_name" in info
    assert "num_classes" in info
    assert "total_params" in info
    assert info["num_classes"] == 4


if __name__ == "__main__":
    # 运行测试
    pytest.main([__file__, "-v"])
