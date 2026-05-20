from typing import Optional

import torch


class RandomNegativeMining:
    def __init__(self, rms_multiplier: float = 1.0, background: int = 0):
        self.rms_multiplier = rms_multiplier
        self.background = background

    def __call__(
        self, targets: torch.Tensor, fg_mask: Optional[torch.Tensor] = None, fg_plus_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        with torch.no_grad():
            fg_mask = fg_mask if fg_mask is not None else targets != self.background
            ng_mask = ~fg_mask if fg_plus_mask is None else ~(fg_mask | fg_plus_mask)
            fg_num = fg_mask.sum().item()
            rms_num = int(self.rms_multiplier * fg_num)
            if rms_num > 0:
                ng_indices = torch.nonzero(ng_mask)
                ng_num = ng_indices.size(0)
                rms_num = min(rms_num, ng_num)
                perm = torch.randperm(ng_num)[:rms_num]
                rms_mask = torch.zeros_like(ng_mask, dtype=torch.bool, device=ng_mask.device)
                indices = ng_indices[perm]
                rms_mask[indices[:, 0], indices[:, 1], indices[:, 2]] = True
            else:
                rms_mask = torch.zeros_like(ng_mask, dtype=torch.bool, device=ng_mask.device)
        return rms_mask
