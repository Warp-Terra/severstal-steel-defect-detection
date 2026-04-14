"""
Export a training checkpoint to a TorchScript module for Kaggle inference.

Examples:
    python3 src/training/export_torchscript.py \
        --checkpoint outputs/unetpp_b4/checkpoints/best_model.pth

    python3 src/training/export_torchscript.py \
        --checkpoint outputs/unetpp_b4/checkpoints/best_model.pth \
        --model-name unetplusplus \
        --encoder efficientnet-b4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


DEFAULT_IMAGE_HEIGHT = 256
DEFAULT_IMAGE_WIDTH = 1600


class ScriptableSwish(nn.Module):
    """TorchScript-friendly swish fallback for older EfficientNet implementations."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)


def load_checkpoint(checkpoint_path: Path) -> Dict[str, Any]:
    """Load a checkpoint with compatibility across torch versions."""
    try:
        checkpoint = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(str(checkpoint_path), map_location="cpu")

    if not isinstance(checkpoint, dict):
        raise TypeError(f"Expected checkpoint dict, got: {type(checkpoint).__name__}")

    return checkpoint


def infer_model_name_from_path(checkpoint_path: Path) -> Optional[str]:
    """Infer model family from a checkpoint path when config metadata is missing."""
    lower_path = str(checkpoint_path).lower()

    if "unetpp" in lower_path or "unetplusplus" in lower_path or "unet++" in lower_path:
        return "unetplusplus"
    if "baseline_unet" in lower_path or "/unet/" in lower_path or lower_path.endswith("unet.pth"):
        return "unet"

    return None


def infer_encoder_from_path(checkpoint_path: Path) -> Optional[str]:
    """Infer encoder name from common naming conventions in the checkpoint path."""
    lower_path = str(checkpoint_path).lower()

    known_encoders = (
        "efficientnet-b0",
        "efficientnet-b1",
        "efficientnet-b2",
        "efficientnet-b3",
        "efficientnet-b4",
        "efficientnet-b5",
        "efficientnet-b6",
        "efficientnet-b7",
        "mobilenet_v2",
        "resnet18",
    )
    for encoder in known_encoders:
        if encoder in lower_path:
            return encoder

    if "unetpp_b4" in lower_path or "_b4" in lower_path:
        return "efficientnet-b4"
    if "baseline_unet" in lower_path or "_b0" in lower_path:
        return "efficientnet-b0"

    return None


def resolve_model_config(
    checkpoint: Dict[str, Any],
    checkpoint_path: Path,
    model_name: Optional[str] = None,
    encoder: Optional[str] = None,
    in_channels: Optional[int] = None,
    classes: Optional[int] = None,
    activation: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Resolve model config from explicit args, checkpoint metadata, and path hints."""
    checkpoint_model_config = checkpoint.get("config", {}).get("model", {})
    if not isinstance(checkpoint_model_config, dict):
        checkpoint_model_config = {}

    config_sources: Dict[str, str] = {}

    resolved_model_name = model_name
    if resolved_model_name is not None:
        config_sources["model_name"] = "cli"
    elif checkpoint_model_config.get("name"):
        resolved_model_name = checkpoint_model_config["name"]
        config_sources["model_name"] = "checkpoint"
    else:
        resolved_model_name = infer_model_name_from_path(checkpoint_path)
        if resolved_model_name is not None:
            config_sources["model_name"] = "path"

    resolved_encoder = encoder
    if resolved_encoder is not None:
        config_sources["encoder"] = "cli"
    elif checkpoint_model_config.get("encoder"):
        resolved_encoder = checkpoint_model_config["encoder"]
        config_sources["encoder"] = "checkpoint"
    else:
        resolved_encoder = infer_encoder_from_path(checkpoint_path)
        if resolved_encoder is not None:
            config_sources["encoder"] = "path"

    if resolved_model_name is None:
        raise ValueError(
            "Could not infer model name from checkpoint metadata or path. "
            "Pass --model-name explicitly."
        )
    if resolved_encoder is None:
        raise ValueError(
            "Could not infer encoder from checkpoint metadata or path. "
            "Pass --encoder explicitly."
        )

    resolved_in_channels = in_channels
    if resolved_in_channels is not None:
        config_sources["in_channels"] = "cli"
    elif checkpoint_model_config.get("in_channels") is not None:
        resolved_in_channels = int(checkpoint_model_config["in_channels"])
        config_sources["in_channels"] = "checkpoint"
    else:
        resolved_in_channels = 3
        config_sources["in_channels"] = "default"

    resolved_classes = classes
    if resolved_classes is not None:
        config_sources["classes"] = "cli"
    elif checkpoint_model_config.get("classes") is not None:
        resolved_classes = int(checkpoint_model_config["classes"])
        config_sources["classes"] = "checkpoint"
    else:
        resolved_classes = 4
        config_sources["classes"] = "default"

    resolved_activation = activation
    if resolved_activation is not None:
        config_sources["activation"] = "cli"
    elif "activation" in checkpoint_model_config:
        resolved_activation = checkpoint_model_config["activation"]
        config_sources["activation"] = "checkpoint"
    else:
        resolved_activation = None
        config_sources["activation"] = "default"

    return {
        "name": str(resolved_model_name).lower(),
        "encoder": resolved_encoder,
        "in_channels": resolved_in_channels,
        "classes": resolved_classes,
        "activation": resolved_activation,
    }, config_sources


def build_model(model_config: Dict[str, Any]) -> torch.nn.Module:
    """Build the eager model matching the training checkpoint."""
    from src.models.model_factory import create_model

    return create_model(
        {
            "name": model_config["name"],
            "encoder": model_config["encoder"],
            "num_classes": model_config["classes"],
            "in_channels": model_config["in_channels"],
            "encoder_weights": None,
            "activation": model_config["activation"],
        }
    )


def make_model_torchscript_compatible(model: nn.Module) -> None:
    """Disable memory-efficient swish implementations that break TorchScript export."""
    try:
        from efficientnet_pytorch import utils as efficientnet_utils  # type: ignore
    except ImportError:
        efficientnet_utils = None

    replacement_module: Optional[nn.Module] = None
    if efficientnet_utils is not None:
        if hasattr(efficientnet_utils, "Swish"):
            replacement_module = efficientnet_utils.Swish()
        elif hasattr(nn, "SiLU"):
            replacement_module = nn.SiLU()
        else:
            replacement_module = ScriptableSwish()
    elif hasattr(nn, "SiLU"):
        replacement_module = nn.SiLU()
    else:
        replacement_module = ScriptableSwish()

    visited = set()
    for module in model.modules():
        if id(module) in visited:
            continue
        visited.add(id(module))

        set_swish = getattr(module, "set_swish", None)
        if callable(set_swish):
            try:
                set_swish(memory_efficient=False)
                continue
            except TypeError:
                try:
                    set_swish(False)
                    continue
                except TypeError:
                    pass

        current_swish = getattr(module, "_swish", None)
        if current_swish is None:
            continue

        swish_class_name = current_swish.__class__.__name__.lower()
        if "memoryefficientswish" in swish_class_name or "swish" in swish_class_name:
            module._swish = replacement_module.__class__() if replacement_module is not None else ScriptableSwish()


def extract_state_dict(checkpoint: Dict[str, Any]) -> Dict[str, Any]:
    """Support both trainer checkpoints and raw state_dict files."""
    state_dict = checkpoint.get("model_state_dict")
    if state_dict is not None:
        return state_dict
    return checkpoint


def export_torchscript(
    checkpoint_path: Path,
    output_path: Path,
    model_config: Dict[str, Any],
    device: str,
    height: int,
    width: int,
) -> float:
    """Export checkpoint to TorchScript and return max diff for a sanity check."""
    checkpoint = load_checkpoint(checkpoint_path)
    state_dict = extract_state_dict(checkpoint)

    model = build_model(model_config).to(device)
    model.load_state_dict(state_dict, strict=True)
    make_model_torchscript_compatible(model)
    model.eval()

    example_input = torch.randn(1, model_config["in_channels"], height, width, device=device)

    with torch.inference_mode():
        eager_output = model(example_input)
        traced = torch.jit.trace(model, example_input, strict=False)
        traced = torch.jit.freeze(traced)
        scripted_output = traced(example_input)
        max_diff = (eager_output - scripted_output).abs().max().item()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    traced.save(str(output_path))
    return max_diff


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a checkpoint to TorchScript (.pt)")
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to the .pth training checkpoint",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output path for the TorchScript file. Defaults to <checkpoint_stem>_scripted.pt",
    )
    parser.add_argument(
        "--model-name",
        default=None,
        help="Override model name, e.g. unet or unetplusplus",
    )
    parser.add_argument(
        "--encoder",
        default=None,
        help="Override encoder name, e.g. efficientnet-b0 or efficientnet-b4",
    )
    parser.add_argument(
        "--in-channels",
        type=int,
        default=None,
        help="Override input channels. Defaults to checkpoint config or 3",
    )
    parser.add_argument(
        "--classes",
        type=int,
        default=None,
        help="Override class count. Defaults to checkpoint config or 4",
    )
    parser.add_argument(
        "--activation",
        default=None,
        help="Override activation. Defaults to checkpoint config or None",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        choices=("cpu", "cuda"),
        help="Device used for loading and tracing. Default: cpu",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=DEFAULT_IMAGE_HEIGHT,
        help=f"Trace input height. Default: {DEFAULT_IMAGE_HEIGHT}",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=DEFAULT_IMAGE_WIDTH,
        help=f"Trace input width. Default: {DEFAULT_IMAGE_WIDTH}",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    output_path = Path(args.output) if args.output else checkpoint_path.with_name(
        f"{checkpoint_path.stem}_scripted.pt"
    )

    checkpoint = load_checkpoint(checkpoint_path)
    model_config, config_sources = resolve_model_config(
        checkpoint=checkpoint,
        checkpoint_path=checkpoint_path,
        model_name=args.model_name,
        encoder=args.encoder,
        in_channels=args.in_channels,
        classes=args.classes,
        activation=args.activation,
    )

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available; falling back to CPU for export.")
        device = "cpu"

    print(f"Checkpoint: {checkpoint_path}")
    print(f"Output: {output_path}")
    print(f"Device: {device}")
    print("Resolved model config:")
    for key in ("name", "encoder", "in_channels", "classes", "activation"):
        source = config_sources.get(key if key != "name" else "model_name", "unknown")
        print(f"  {key}: {model_config[key]} ({source})")

    max_diff = export_torchscript(
        checkpoint_path=checkpoint_path,
        output_path=output_path,
        model_config=model_config,
        device=device,
        height=args.height,
        width=args.width,
    )

    print(f"TorchScript export complete: {output_path}")
    print(f"Sanity check max abs diff: {max_diff:.8f}")


if __name__ == "__main__":
    main()
