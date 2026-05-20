from typing import Dict, List, Optional, Tuple, Union

from torch import Tensor, nn


class CombinedLoss(nn.Module):
    def __init__(self, losses: Union[List[nn.Module], nn.Module], weights: Optional[Dict[str, float]] = None):
        super().__init__()
        if isinstance(losses, list):
            assert len(losses) == len(weights)
            assert sum(weights.values()) == 1.0
            self.losses = {v.__class__.__name__: v for v in losses}
            self.weights = weights
        elif isinstance(losses, nn.Module):
            self.losses = {losses.__class__.__name__: losses}
            self.weights = {losses.__class__.__name__: 1.0}
        else:
            raise NotImplementedError(f"Loss type {type(losses)} is not supported")

    def forward(self, pred: Tensor, target: Tensor) -> Tuple[Dict[str, Tensor], Tensor]:
        result = {}
        total = 0
        for loss_name, loss in self.losses.items():
            weight = self.weights.get(loss_name)
            loss_value = weight * loss(pred, target)
            result[loss_name] = loss_value
            total += loss_value
        return result, total
