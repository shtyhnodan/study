from torch import nn
from typing import List, Union, Optional, Dict, Tuple
from torch import Tensor


class CombinedLoss(nn.Module):
    def __init__(self, losses: Union[List[nn.Module], nn.Module], weights: Optional[Dict[str, float]] = None):
        super().__init__()
        if isinstance(losses, list):
            assert len(losses) == len(weights)
            assert sum(weights.values()) == 1.0
            self.losses = {v.__class__.__name__: v for v in losses}
            self.weights = weights
        else:
            self.losses = nn.ModuleList([losses])
            self.weights = {losses.__class__.__name__: 1.0}

    def forward(self, pred: Tensor, target: Tensor) -> Tuple[Dict[str, Tensor], Tensor]:
        result = {}
        total = 0
        for loss_name, loss in self.losses.items():
            weight = self.weights.get(loss_name)
            loss_value = weight * loss(pred, target)
            result[loss_name] = loss_value
            total += loss_value
        return result, total
