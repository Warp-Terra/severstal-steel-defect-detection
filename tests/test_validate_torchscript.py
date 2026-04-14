"""
Regression tests for TorchScript validation helpers.
"""

import pytest
import torch


def test_get_finite_sample_mask_flags_only_bad_samples():
    from src.training.validate_torchscript import get_finite_sample_mask

    outputs = torch.tensor(
        [
            [[[0.0, 1.0]]],
            [[[float("nan"), 0.5]]],
            [[[1.0, 2.0]]],
        ]
    )

    finite_mask = get_finite_sample_mask(outputs)

    assert finite_mask.tolist() == [True, False, True]


def test_metric_state_matches_perfect_prediction():
    from src.training.validate_torchscript import (
        finalize_metric_state,
        init_metric_state,
        update_metric_state,
    )

    device = torch.device("cpu")
    state = init_metric_state(num_classes=4, device=device)

    masks = torch.zeros(1, 4, 2, 2)
    masks[:, 0, 0, 0] = 1.0
    masks[:, 1, 1, 1] = 1.0

    outputs = torch.full((1, 4, 2, 2), -10.0)
    outputs[:, 0, 0, 0] = 10.0
    outputs[:, 1, 1, 1] = 10.0

    update_metric_state(state, outputs, masks)
    metrics = finalize_metric_state(state)

    assert metrics["evaluated_images"] == 1
    assert metrics["hard_dice"] == pytest.approx(1.0, rel=1e-6)
    assert metrics["soft_dice"] > 0.99
    assert len(metrics["hard_dice_per_class"]) == 4
    assert metrics["hard_dice_per_class"][0] == pytest.approx(1.0, rel=1e-6)
    assert metrics["hard_dice_per_class"][1] == pytest.approx(1.0, rel=1e-6)
