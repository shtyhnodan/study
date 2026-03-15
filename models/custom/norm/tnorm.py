from typing import List, Tuple

import torch
from torch import nn


class _BaseNorm(nn.Module):
    def __init__(self, num_features: int, l1: float = 1.0, l2: float = 0.01, beta: float = 0.0, eps: float = 1e-5):
        super().__init__()
        self.weight_1 = nn.Parameter(torch.zeros(num_features).fill_(l1))
        self.weight_2 = nn.Parameter(torch.zeros(num_features).fill_(l2))
        self.bias = nn.Parameter(torch.zeros(num_features).fill_(beta))
        self.eps = eps

    def _norm(self, x: torch.Tensor, dims: List[int]) -> torch.Tensor:
        mean = x.mean(dim=dims, keepdim=True)
        var = x.var(dim=dims, keepdim=True, unbiased=False)
        return (x - mean) / torch.sqrt(var + self.eps)

    @staticmethod
    def _mask(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            mask_1 = (x >= 0).type_as(x)
            mask_2 = 1 - mask_1
        return mask_1, mask_2

    @staticmethod
    def _check_input_dim(x: torch.Tensor, dims: List[int]) -> None:
        if x.dim() not in dims:
            str_dim_names = " or ".join([f"{d}D" for d in dims])
            raise ValueError(f"expected {str_dim_names} input (got {x.dim()}D input)")


class AdaptiveBatchNorm1d(_BaseNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._check_input_dim(x, [2, 3])
        if x.dim() == 2:
            x = self._norm(x, [0])  # [BC]
            mask_1, mask_2 = self._mask(x)
            return x * (
                self.weight_1.unsqueeze(0) * mask_1 + self.weight_2.unsqueeze(0) * mask_2
            ) + self.bias.unsqueeze(0)
        else:
            x = self._norm(x, [0, 2])
            mask_1, mask_2 = self._mask(x)
            return x * (
                self.weight_1.unsqueeze(0).unsqueeze(-1) * mask_1 + self.weight_2.unsqueeze(0).unsqueeze(-1) * mask_2
            ) + self.bias.unsqueeze(0).unsqueeze(-1)


class AdaptiveBatchNorm2d(_BaseNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._check_input_dim(x, [3, 4])
        if x.dim() == 3:
            x = self._norm(x, [0, 2])  # [BCH]
            mask_1, mask_2 = self._mask(x)
            return x * (
                self.weight_1.unsqueeze(0).unsqueeze(-1) * mask_1 + self.weight_2.unsqueeze(0).unsqueeze(-1) * mask_2
            ) + self.bias.unsqueeze(0).unsqueeze(-1)
        else:
            x = self._norm(x, [0, 2, 3])  # [BCHW]
            mask_1, mask_2 = self._mask(x)
            return x * (
                self.weight_1.unsqueeze(0).unsqueeze(-1).unsqueeze(-1) * mask_1
                + self.weight_2.unsqueeze(0).unsqueeze(-1).unsqueeze(-1) * mask_2
            ) + self.bias.unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
