"""
模型工厂
统一管理模型创建和配置
"""

from typing import Dict, Any, Optional
import torch.nn as nn

from .unet import UNet, UNetPlusPlus, MODEL_CONFIGS


def create_model(
    config: Dict[str, Any]
) -> nn.Module:
    """
    根据配置创建模型

    Args:
        config: 模型配置字典，包含:
            - name: 模型名称 ('unet', 'unetplusplus')
            - encoder: 编码器名称
            - num_classes: 类别数
            - encoder_weights: 预训练权重
            - activation: 激活函数
            - freeze_encoder: 是否冻结编码器

    Returns:
        模型实例
    """
    model_name = config.get('name', 'unet').lower()

    # 合并默认参数
    default_params = {
        'encoder_name': config.get('encoder', 'efficientnet-b0'),
        'encoder_weights': config.get('encoder_weights', 'imagenet'),
        'in_channels': config.get('in_channels', 3),
        'classes': config.get('num_classes', 4),
        'activation': config.get('activation', None),
        'freeze_encoder': config.get('freeze_encoder', False),
    }

    # 创建模型
    if model_name == 'unet':
        return UNet(**default_params)
    elif model_name in ['unetplusplus', 'unet++']:
        return UNetPlusPlus(**default_params)
    else:
        raise ValueError(f"Unknown model: {model_name}")


def get_model_info(model: nn.Module) -> Dict[str, Any]:
    """获取模型信息"""
    if hasattr(model, 'get_info'):
        return model.get_info()
    else:
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return {
            'total_params': total_params,
            'trainable_params': trainable_params,
        }


def list_models():
    """列出所有可用模型"""
    print("Available model configs:")
    print("-" * 60)
    for name, cfg in MODEL_CONFIGS.items():
        print(f"  {name}")
        print(f"    Description: {cfg['description']}")
        print(f"    Encoder: {cfg['encoder_name']}")
        print()


if __name__ == "__main__":
    list_models()
