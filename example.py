from pathlib import Path

import torch
import torch.nn as nn

from models.custom.norm.tnorm import AdaptiveBatchNorm2d
from models.registry import MODELS

MODELS.discover(start_path=Path(__file__).parent / "models", package_name="models")


def run_batch_norm(input_data: torch.Tensor):
    bn = nn.BatchNorm2d(num_features=3, affine=True)

    with torch.no_grad():
        bn.weight.fill_(2.0)
        bn.bias.fill_(10.0)

    output = bn(input_data)

    loss = output.sum()
    loss.backward()

    print("Параметры слоя:")
    print(f"Gamma (weight): {bn.weight.data}")
    print(f"Beta (bias):   {bn.bias.data}")

    print("\nГрадиенты (вычислены во время backward):")
    print(f"Градиент для Gamma: {bn.weight.grad}")
    print(f"Градиент для Beta:  {bn.bias.grad}")


def run_tnorm(input_data: torch.Tensor):
    tn = AdaptiveBatchNorm2d(num_features=3)
    with torch.no_grad():
        tn.weight_1.fill_(2.0)
        tn.weight_2.fill_(0.2)
        tn.bias.fill_(10.0)
    output = tn(input_data)
    loss = output.sum()
    loss.backward()
    print("Параметры слоя:")
    print(f"Gamma (weight_1): {tn.weight_1.data}")
    print(f"Gamma (weight_2): {tn.weight_2.data}")
    print(f"Beta (bias):   {tn.bias.data}")

    print("\nГрадиенты (вычислены во время backward):")
    print(f"Градиент для Gamma-1: {tn.weight_1.grad}")
    print(f"Градиент для Gamma-2: {tn.weight_2.grad}")
    print(f"Градиент для Beta:  {tn.bias.grad}")


if __name__ == "__main__":
    input_data = torch.randn([1, 3, 2, 2], requires_grad=True)
    run_batch_norm(input_data)
    run_tnorm(input_data)
