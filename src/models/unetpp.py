"""
UNet++ model implementation for Severstal steel defect detection.
This is a separate file from unet.py to maintain backward compatibility.
"""
import torch
import torch.nn as nn
try:
    import segmentation_models_pytorch as smp
except ImportError:
    smp = None


class UNetPlusPlus(nn.Module):
    """
    UNet++ (Nested U-Net) architecture.
    Uses nested skip connections for better multi-scale feature fusion.
    """
    def __init__(
        self,
        encoder_name: str = 'efficientnet-b4',
        encoder_weights: str = 'imagenet',
        in_channels: int = 3,
        classes: int = 4,
        activation: str = None,
    ):
        super().__init__()
        if smp is None:
            raise ImportError(
                "segmentation_models_pytorch is required. "
                "Install with: pip install segmentation-models-pytorch"
            )

        self.model = smp.UnetPlusPlus(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
            activation=activation,
        )

        # Store config for reference
        self.config = {
            'encoder_name': encoder_name,
            'encoder_weights': encoder_weights,
            'in_channels': in_channels,
            'classes': classes,
            'activation': activation,
        }

    def forward(self, x):
        return self.model(x)

    @property
    def encoder(self):
        """Expose the wrapped encoder for compatibility with shared tooling."""
        return self.model.encoder

    def get_model_info(self):
        """Return model information."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        return {
            'name': 'UNetPlusPlus',
            'config': self.config,
            'total_params': total_params,
            'trainable_params': trainable_params,
        }

    def get_info(self):
        """Alias used by generic model helpers."""
        return self.get_model_info()


def create_unetpp_model(
    encoder_name: str = 'efficientnet-b4',
    encoder_weights: str = 'imagenet',
    in_channels: int = 3,
    classes: int = 4,
    activation: str = None,
):
    """Factory function to create UNet++ model."""
    return UNetPlusPlus(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=classes,
        activation=activation,
    )


if __name__ == '__main__':
    # Quick test
    print("Testing UNetPlusPlus model...")
    model = UNetPlusPlus(encoder_name='efficientnet-b4')
    info = model.get_model_info()
    print(f"Model: {info['name']}")
    print(f"Total params: {info['total_params']:,}")
    print(f"Trainable params: {info['trainable_params']:,}")

    # Test forward pass
    x = torch.randn(2, 3, 256, 1600)
    with torch.no_grad():
        y = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print("✓ Model test passed!")
