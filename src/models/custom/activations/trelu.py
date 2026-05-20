import torch
from torch import Tensor, nn, tensor


class TReLU(nn.Module):
    def __init__(self, r1: float = None, r2: float = None):
        super(TReLU, self).__init__()
        self.r1 = nn.Parameter(tensor(r1))
        self.r2 = nn.Parameter(tensor(r2))

    def forward(self, input: Tensor) -> Tensor:
        with torch.no_grad():
            r1_mask = (input >= 0).type_as(input)
            r2_mask = 1 - r1_mask
        return input * (self.r1 * r1_mask + self.r2 * r2_mask)
