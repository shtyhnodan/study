from typing import Any, Dict, List, Optional, Union

import segmentation_models_pytorch as smp
import torch

from src.models.custom.loss.combine import CombinedLoss

custom_loss_map = {
    smp.losses.FocalLoss.__name__: smp.losses.FocalLoss,
    smp.losses.DiceLoss.__name__: smp.losses.DiceLoss,
}


def make_loss(loss_cfg: Dict[str, Any], device: torch.device) -> torch.nn.Module:
    assert isinstance(loss_cfg, dict)
    for k, v in loss_cfg.items():
        if isinstance(v, Dict) and set(v) == {"type", "value"} and v["type"] in ["Tensor", "tensor"]:
            value = torch.tensor(v["value"])
            value = value.to(device)
            loss_cfg[k] = value
    loss_name = loss_cfg.pop("type")
    if loss_name in custom_loss_map:
        loss = custom_loss_map[loss_name](**loss_cfg)
    else:
        loss = getattr(torch.nn, loss_name)(**loss_cfg)
    return loss


def build_combined_loss(
    losses_cfg: Union[List[Dict[str, Any]], Dict[str, Any]],
    device: torch.device,
    weights: Optional[Dict[str, float]] = None,
) -> CombinedLoss:
    """Can process any Arparser default type + Tensor. For tensor type need to set them like this:
    "weight": {"type": "Tensor", "value": torch-autoconversion-value}

    Example 1:
    build_combined_loss(
        losses_cfg=[
            {
                "type": "CrossEntropyLoss",
                "weight": {
                    "type": "Tensor", # or "tensor"
                    "value": [1,2,3,4],
                },
                "ignore_index": -1,
                "reduction": "mean",
            },
            {...}
        ],
        weights={"CrossEntropyLoss": 0.5, "DiceLoss": 0.5}
    )

    Example 2:
    build_combined_loss(
        losses_cfg={
            "type": CrossEntropyLoss,
            "weight": {
                "type": "Tensor" # or "tensor"
                "value": [1,2,3,4],
            },
            "ignore_index": -1,
            "reduction": "mean",
        },
        weights=None # or 1
    )
    """
    losses_cfg_ = losses_cfg.copy()
    if isinstance(losses_cfg_, list):
        losses = [make_loss(loss_cfg=loss_cfg, device=device) for loss_cfg in losses_cfg_]
    else:
        losses = make_loss(loss_cfg=losses_cfg_, device=device)
    return CombinedLoss(losses=losses, weights=weights)
