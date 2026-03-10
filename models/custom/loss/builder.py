import torch
from models.custom.loss.dice import DiceLoss
from models.custom.loss.combine import CombinedLoss
from typing import Dict, Any, List, Union, Optional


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
    losses = []
    for loss_cfg in losses_cfg_:
        assert isinstance(loss_cfg, dict)
        for k, v in loss_cfg.items():
            if isinstance(v, Dict) and set(v) == {"type", "value"} and v["type"] in ["Tensor", "tensor"]:
                value = torch.tensor(v["value"])
                value = value.to(device)
                loss_cfg[k] = value
        loss_name = loss_cfg.pop("type")
        if loss_name == DiceLoss.__name__:
            loss = DiceLoss(**loss_cfg)
        else:
            loss = getattr(torch.nn, loss_name)(**loss_cfg)
        losses.append(loss)
    return CombinedLoss(losses=losses, weights=weights)
