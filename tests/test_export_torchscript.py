"""
Regression tests for TorchScript export helpers.
"""

from pathlib import Path
import torch
from torch import nn


def test_resolve_model_config_uses_checkpoint_metadata_when_available():
    from src.training.export_torchscript import resolve_model_config

    checkpoint = {
        "config": {
            "model": {
                "name": "unetplusplus",
                "encoder": "efficientnet-b4",
                "in_channels": 3,
                "classes": 4,
                "activation": None,
            }
        }
    }

    model_config, sources = resolve_model_config(
        checkpoint=checkpoint,
        checkpoint_path=Path("outputs/unetpp_b4/checkpoints/best_model.pth"),
    )

    assert model_config["name"] == "unetplusplus"
    assert model_config["encoder"] == "efficientnet-b4"
    assert model_config["in_channels"] == 3
    assert model_config["classes"] == 4
    assert sources["model_name"] == "checkpoint"
    assert sources["encoder"] == "checkpoint"


def test_resolve_model_config_falls_back_to_path_inference():
    from src.training.export_torchscript import resolve_model_config

    checkpoint = {"best_dice": 0.7675}

    model_config, sources = resolve_model_config(
        checkpoint=checkpoint,
        checkpoint_path=Path("outputs/unetpp_b4/checkpoints/best_model.pth"),
    )

    assert model_config["name"] == "unetplusplus"
    assert model_config["encoder"] == "efficientnet-b4"
    assert model_config["in_channels"] == 3
    assert model_config["classes"] == 4
    assert sources["model_name"] == "path"
    assert sources["encoder"] == "path"


def test_resolve_model_config_requires_explicit_values_when_no_hints_exist():
    from src.training.export_torchscript import resolve_model_config

    checkpoint = {}

    try:
        resolve_model_config(
            checkpoint=checkpoint,
            checkpoint_path=Path("best_model.pth"),
        )
    except ValueError as exc:
        assert "model name" in str(exc).lower()
    else:
        raise AssertionError("Expected ValueError when model metadata cannot be inferred")


def test_make_model_torchscript_compatible_uses_set_swish_when_available():
    from src.training.export_torchscript import make_model_torchscript_compatible

    class DummyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.called_with = None

        def set_swish(self, memory_efficient=False):
            self.called_with = memory_efficient

    class DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.block = DummyBlock()

    model = DummyModel()
    make_model_torchscript_compatible(model)

    assert model.block.called_with is False


def test_make_model_torchscript_compatible_replaces_private_swish_module():
    from src.training.export_torchscript import make_model_torchscript_compatible

    class MemoryEfficientSwish(nn.Module):
        def forward(self, x):
            return x

    class DummyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self._swish = MemoryEfficientSwish()

    class DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.block = DummyBlock()

    model = DummyModel()
    before_name = model.block._swish.__class__.__name__
    make_model_torchscript_compatible(model)
    after_name = model.block._swish.__class__.__name__

    assert before_name == "MemoryEfficientSwish"
    assert after_name != "MemoryEfficientSwish"
