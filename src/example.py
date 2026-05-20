from pathlib import Path

import torch
import torch.nn as nn

from src.models.custom.norm.adaptive_bn import AdaptiveBatchNorm
from src.models.custom.norm.adaptive_gn import AdaptiveGroupNorm
from src.models.registry import MODELS

MODELS.discover(start_path=Path(__file__).parent / "models", package_name="models")


def run_batch_norm(input_data: torch.Tensor, num_features: int):
    bn = nn.BatchNorm2d(num_features=num_features)

    with torch.no_grad():
        bn.weight.fill_(1.0)
        bn.bias.fill_(0.0)

    output = bn(input_data)

    loss = output.sum()
    loss.backward()

    print("Layer parameters:")
    print(f"Gamma (weight): {bn.weight.data}")
    print(f"Beta (bias):   {bn.bias.data}")
    print("Gradients (computed during backward):")
    print(f"Gradient for Gamma: {bn.weight.grad}")
    print(f"Gradient for Beta:  {bn.bias.grad}")


def run_abn(input_data: torch.Tensor, num_features: int):
    tn = AdaptiveBatchNorm(num_features=num_features)
    with torch.no_grad():
        tn.weight_1.fill_(1.0)
        tn.weight_2.fill_(0.01)
        tn.bias.fill_(0.0)
    output = tn(input_data)
    loss = output.sum()
    loss.backward()
    print("Layer parameters:")
    print(f"Gamma (weight_1): {tn.weight_1.data}")
    print(f"Gamma (weight_2): {tn.weight_2.data}")
    print(f"Beta (bias):   {tn.bias.data}")
    print("Gradients (computed during backward):")
    print(f"Gradient for Gamma-1: {tn.weight_1.grad}")
    print(f"Gradient for Gamma-2: {tn.weight_2.grad}")
    print(f"Gradient for Beta:  {tn.bias.grad}")


def run_gn(input_data: torch.Tensor, num_groups: int, num_channels: int):
    bn = nn.GroupNorm(num_groups=num_groups, num_channels=num_channels, affine=True)

    with torch.no_grad():
        bn.weight.fill_(1.0)
        bn.bias.fill_(0.0)

    output = bn(input_data)

    loss = output.sum()
    loss.backward()

    print("Layer parameters:")
    print(f"Gamma (weight): {bn.weight.data}")
    print(f"Beta (bias):   {bn.bias.data}")

    print("Gradients (computed during backward):")
    print(f"Gradient for Gamma: {bn.weight.grad}")
    print(f"Gradient for Beta:  {bn.bias.grad}")


def run_agn(input_data: torch.Tensor, num_groups: int, num_channels: int):
    tn = AdaptiveGroupNorm(num_groups=num_groups, num_channels=num_channels)
    with torch.no_grad():
        tn.weight_1.fill_(1.0)
        tn.weight_2.fill_(0.01)
        tn.bias.fill_(0.0)
    output = tn(input_data)
    loss = output.sum()
    loss.backward()
    print("Layer parameters:")
    print(f"Gamma (weight_1): {tn.weight_1.data}")
    print(f"Gamma (weight_2): {tn.weight_2.data}")
    print(f"Beta (bias):   {tn.bias.data}")
    print("Gradients (computed during backward):")
    print(f"Gradient for Gamma-1: {tn.weight_1.grad}")
    print(f"Gradient for Gamma-2: {tn.weight_2.grad}")
    print(f"Gradient for Beta:  {tn.bias.grad}")


if __name__ == "__main__":
    input_data = torch.tensor(
        [
            [
                [[0.9269, 1.4660], [0.8456, -0.9030]],
                [[0.6109, -0.5566], [0.9789, -0.5555]],
                [[-0.4688, 0.0748], [-0.3223, 0.9027]],
                [[0.6968, 0.6958], [-0.3815, 0.2696]],
            ],
            [
                [[-0.6920, 1.6887], [-1.3743, 0.6102]],
                [[0.0465, 1.6644], [0.2609, 0.0228]],
                [[0.5870, -0.1086], [0.7261, -0.2396]],
                [[0.3149, -0.0876], [-1.6509, -0.7967]],
            ],
        ],
        requires_grad=True,
    )
    # print("Batch norm:")
    # run_batch_norm(input_data, num_features=4)
    # print("\nAdaptive Batch norm:")
    # run_abn(input_data, num_features=4)
    print("Group norm: ")
    run_gn(input_data, num_groups=2, num_channels=4)
    print("\nAdaptive Group norm: ")
    run_agn(input_data, num_groups=2, num_channels=4)
