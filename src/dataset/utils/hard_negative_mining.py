from typing import Tuple

import torch


class HardNegativeMining:
    def __init__(self, hnm_multiplier: float = 1.0, confidence: float = 0.5, background: int = 0):
        self.hnm_multiplier = hnm_multiplier
        self.confidence = confidence
        self.background = background

    def _confidence_mask(self, logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        probs = torch.softmax(logits, dim=1)
        probs, logits_out = probs.max(dim=1)
        confidence_threshold = probs.max() * self.confidence
        confidence_mask = probs >= confidence_threshold
        return confidence_mask, logits_out

    def _nms_mask(
        self, confidence_mask: torch.Tensor, incorrect_mask: torch.Tensor, foreground_mask: torch.Tensor
    ) -> torch.Tensor:
        nms_mask = incorrect_mask & confidence_mask
        nms_indices = torch.nonzero(nms_mask)
        fg_num = foreground_mask.sum().item()
        nms_num = min(int(fg_num * self.hnm_multiplier), nms_indices.size(0))
        perm = torch.randperm(nms_indices.size(0))[:nms_num]
        nms_indices = nms_indices[perm]
        nms_mask = torch.zeros_like(nms_mask, device=nms_mask.device)
        nms_mask[nms_indices[:, 0], nms_indices[:, 1], nms_indices[:, 2]] = True
        return nms_mask

    def __call__(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            confidence_mask, logits_out = self._confidence_mask(logits)
            incorrect_mask = targets != logits_out
            foreground_mask = targets != self.background
            nms_mask = self._nms_mask(
                confidence_mask=confidence_mask, incorrect_mask=incorrect_mask, foreground_mask=foreground_mask
            )
            return nms_mask
