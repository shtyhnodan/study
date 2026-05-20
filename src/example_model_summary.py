from pathlib import Path

import torch
from torchinfo import summary
from torchview import draw_graph

from src.models import EncoderDecoder
from src.models.configs.fabric import ConfigName, ModelConfigFabric
from src.models.registry import MODELS


def peak_memory(model, input_size):
    input_data = torch.tensor(torch.randn(input_size), device=device)
    out = model(input_data)
    ce_loss = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss = ce_loss(out, torch.randn(out.shape, device=device))
    loss.backward()
    optimizer.step()
    print(f"Peak memory: {torch.cuda.max_memory_allocated() / 1024 ** 3:.2f} GB")


def summary_model(model, input_size):
    summary(model, input_size, depth=6, device=device_name)


def visualize_model(model, input_size):
    model_graph = draw_graph(model, input_size=input_size, depth=6, expand_nested=True, device=device)
    model_graph.visual_graph.render(format="png")


if __name__ == "__main__":
    MODELS.discover(start_path=Path(__file__).parent / "models", package_name="models")
    model = EncoderDecoder(cfg=ModelConfigFabric.create(name=ConfigName.VIT_MLP_MIXER_HAM_HEAD))
    device_name = "mps"
    device = torch.device(device_name)
    model.backbone.to(device)
    model.decode_head.to(device)
    input_size = (
        1,
        11,
        240,
        240,
    )  # BCHW batch_size (16) C - Channels (11), H*W - Height, width
    summary_model(model=model, input_size=input_size)
    peak_memory(model=model, input_size=input_size)
    # visualize_model(model=model, input_size=input_size)
