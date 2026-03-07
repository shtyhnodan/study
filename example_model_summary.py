from pathlib import Path

import torch
from torchinfo import summary

from models.configs.fabric import ConfigName, ModelConfigFabric

from torchview import draw_graph
from models.encoder_decoder import EncoderDecoder
from models.registry import MODELS

if __name__ == "__main__":
    MODELS.discover(start_path=Path(__file__).parent / "models", package_name="models")
    model = EncoderDecoder(cfg=ModelConfigFabric.create(name=ConfigName.AS_MLP_MIXER_HAM_HEAD_WITH_TRELU))
    device_name = "cpu"
    device = torch.device(device_name)
    model.backbone.to(device)
    model.decode_head.to(device)
    input_size = (1, 11, 240, 240)
    summary(model, input_size, depth=6, device=device_name)
    # model_graph = draw_graph(model, input_size=input_size, depth=6, expand_nested=True, device=device)
    # model_graph.visual_graph.render(format='png')
