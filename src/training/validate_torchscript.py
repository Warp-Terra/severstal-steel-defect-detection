"""
Validate a TorchScript segmentation model on the local validation split.

Examples:
    python3 src/training/validate_torchscript.py \
        --model-path outputs/unetpp_b4/checkpoints/best_model_scripted.pt

    python3 src/training/validate_torchscript.py \
        --model-path outputs/unetpp_b4/checkpoints/best_model_scripted.pt \
        --config configs/train_unetpp_b4.json \
        --device cuda \
        --batch-size 2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.data.dataset import SteelDataset
from src.data.transforms import get_validation_transforms


class SteelValidationDataset(SteelDataset):
    """Validation dataset that also returns image ids for diagnostics."""

    def __getitem__(self, idx):
        image, mask = super().__getitem__(idx)
        return str(self.image_ids[idx]), image, mask


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate a TorchScript model on val split")
    parser.add_argument(
        "--model-path",
        required=True,
        help="Path to TorchScript model (.pt)",
    )
    parser.add_argument(
        "--config",
        default="configs/train_unetpp_b4.json",
        help="Training config used to locate val split and images dir",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="Runtime device. Default: auto",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override validation batch size. Defaults to config batch size",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Override DataLoader workers. Defaults to config value or 0",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Only evaluate the first N validation images",
    )
    return parser.parse_args()


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r") as f:
        return json.load(f)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    return torch.device(device_arg)


def resolve_batch_size(config: Dict[str, Any], batch_size_override: int | None) -> int:
    if batch_size_override is not None:
        return batch_size_override
    return int(config.get("training", {}).get("batch_size", 2))


def resolve_num_workers(config: Dict[str, Any], num_workers_override: int | None) -> int:
    if num_workers_override is not None:
        return num_workers_override
    if "num_workers" in config.get("data", {}):
        return int(config["data"]["num_workers"])
    if "num_workers" in config.get("training", {}):
        return int(config["training"]["num_workers"])
    return 0


def resolve_images_dir(config: Dict[str, Any]) -> Path:
    data_config = config.get("data", {})
    images_dir = data_config.get("val_images_dir") or data_config.get("train_images_dir")
    if not images_dir:
        raise KeyError("Could not resolve images dir from config['data']")
    return Path(images_dir)


def create_validation_dataset(config: Dict[str, Any], max_images: int | None) -> SteelValidationDataset:
    data_config = config.get("data", {})
    val_split = Path(data_config["val_split"])
    if not val_split.exists():
        raise FileNotFoundError(f"Validation split not found: {val_split}")

    images_dir = resolve_images_dir(config)
    if not images_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {images_dir}")

    val_df = pd.read_csv(val_split)
    if max_images is not None:
        keep_ids = val_df["ImageId"].drop_duplicates().tolist()[:max_images]
        val_df = val_df[val_df["ImageId"].isin(keep_ids)].copy()

    return SteelValidationDataset(
        df=val_df,
        images_dir=str(images_dir),
        transforms=get_validation_transforms(),
        phase="val",
    )


def init_metric_state(num_classes: int, device: torch.device) -> Dict[str, Any]:
    return {
        "num_classes": num_classes,
        "evaluated_images": 0,
        "hard_intersection": torch.tensor(0.0, device=device),
        "hard_union": torch.tensor(0.0, device=device),
        "soft_intersection": torch.tensor(0.0, device=device),
        "soft_union": torch.tensor(0.0, device=device),
        "hard_intersection_per_class": torch.zeros(num_classes, device=device),
        "hard_union_per_class": torch.zeros(num_classes, device=device),
        "soft_intersection_per_class": torch.zeros(num_classes, device=device),
        "soft_union_per_class": torch.zeros(num_classes, device=device),
    }


def get_finite_sample_mask(outputs: torch.Tensor) -> torch.Tensor:
    """Return a per-sample mask indicating whether all logits are finite."""
    flattened = outputs.view(outputs.shape[0], -1)
    return torch.isfinite(flattened).all(dim=1)


def update_metric_state(state: Dict[str, Any], outputs: torch.Tensor, masks: torch.Tensor) -> None:
    pred_prob = torch.sigmoid(outputs)
    pred_hard = (pred_prob > 0.5).float()

    state["evaluated_images"] += int(outputs.shape[0])
    state["hard_intersection"] += (pred_hard * masks).sum()
    state["hard_union"] += pred_hard.sum() + masks.sum()
    state["soft_intersection"] += (pred_prob * masks).sum()
    state["soft_union"] += pred_prob.sum() + masks.sum()

    for class_idx in range(state["num_classes"]):
        pred_hard_c = pred_hard[:, class_idx]
        pred_prob_c = pred_prob[:, class_idx]
        target_c = masks[:, class_idx]

        state["hard_intersection_per_class"][class_idx] += (pred_hard_c * target_c).sum()
        state["hard_union_per_class"][class_idx] += pred_hard_c.sum() + target_c.sum()
        state["soft_intersection_per_class"][class_idx] += (pred_prob_c * target_c).sum()
        state["soft_union_per_class"][class_idx] += pred_prob_c.sum() + target_c.sum()


def finalize_metric_state(state: Dict[str, Any]) -> Dict[str, Any]:
    smooth = 1e-5
    num_classes = state["num_classes"]

    hard_dice = 0.0
    if state["hard_union"].item() > 0:
        hard_dice = ((2.0 * state["hard_intersection"] + smooth) / (state["hard_union"] + smooth)).item()

    soft_dice = 0.0
    if state["soft_union"].item() > 0:
        soft_dice = ((2.0 * state["soft_intersection"] + smooth) / (state["soft_union"] + smooth)).item()

    hard_dice_per_class = []
    soft_dice_per_class = []
    for class_idx in range(num_classes):
        if state["hard_union_per_class"][class_idx] > 0:
            hard_dice_per_class.append(
                ((2.0 * state["hard_intersection_per_class"][class_idx] + smooth) /
                 (state["hard_union_per_class"][class_idx] + smooth)).item()
            )
        else:
            hard_dice_per_class.append(0.0)

        if state["soft_union_per_class"][class_idx] > 0:
            soft_dice_per_class.append(
                ((2.0 * state["soft_intersection_per_class"][class_idx] + smooth) /
                 (state["soft_union_per_class"][class_idx] + smooth)).item()
            )
        else:
            soft_dice_per_class.append(0.0)

    return {
        "evaluated_images": state["evaluated_images"],
        "hard_dice": hard_dice,
        "soft_dice": soft_dice,
        "hard_dice_per_class": hard_dice_per_class,
        "soft_dice_per_class": soft_dice_per_class,
    }


def main() -> None:
    args = parse_args()

    model_path = Path(args.model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"TorchScript model not found: {model_path}")

    config_path = Path(args.config)
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    config = load_json(config_path)
    device = resolve_device(args.device)
    batch_size = resolve_batch_size(config, args.batch_size)
    num_workers = resolve_num_workers(config, args.num_workers)

    dataset = create_validation_dataset(config, args.max_images)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = torch.jit.load(str(model_path), map_location=device)
    model = model.to(device)
    model.eval()

    metric_state = init_metric_state(num_classes=dataset.NUM_CLASSES, device=device)
    bad_image_ids: List[str] = []
    bad_batches = 0

    print(f"Model: {model_path}")
    print(f"Config: {config_path}")
    print(f"Device: {device}")
    print(f"Validation images: {len(dataset)}")
    print(f"Batch size: {batch_size}")
    print(f"Num workers: {num_workers}")

    with torch.inference_mode():
        for image_ids, images, masks in tqdm(loader, desc="Validating TorchScript"):
            images = images.to(device, non_blocking=(device.type == "cuda"))
            masks = masks.to(device, non_blocking=(device.type == "cuda"))

            outputs = model(images)
            finite_mask = get_finite_sample_mask(outputs)

            if not finite_mask.all():
                bad_batches += 1
                for idx, is_finite in enumerate(finite_mask.tolist()):
                    if not is_finite:
                        bad_image_ids.append(str(image_ids[idx]))

            if finite_mask.any():
                update_metric_state(metric_state, outputs[finite_mask], masks[finite_mask])

    metrics = finalize_metric_state(metric_state)

    print("\nValidation summary")
    print(f"  Evaluated images: {metrics['evaluated_images']}/{len(dataset)}")
    print(f"  Non-finite batches: {bad_batches}")
    print(f"  Non-finite images: {len(bad_image_ids)}")
    if bad_image_ids:
        print(f"  First bad image ids: {bad_image_ids[:10]}")

    print(f"  Hard Dice: {metrics['hard_dice']:.4f}")
    print(f"  Soft Dice: {metrics['soft_dice']:.4f}")
    print(f"  Hard Dice per class: {[f'{v:.4f}' for v in metrics['hard_dice_per_class']]}")
    print(f"  Soft Dice per class: {[f'{v:.4f}' for v in metrics['soft_dice_per_class']]}")

    if bad_image_ids:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
