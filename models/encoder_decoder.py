from typing import Any, Dict

from torch import device as torch_device
from torch import nn

from models.builder import build_model
from models.configs.fabric import ConfigName, ModelConfigFabric


class EncoderDecoder(nn.Module):
    def __init__(self, cfg: Dict[str, Any] = None):
        super(EncoderDecoder, self).__init__()
        if cfg is None:
            cfg = ModelConfigFabric.create(name=ConfigName.MLP_MIXER_HAM_HEAD)
        # model = revert_sync_batchnorm(model)

        self.backbone = build_model(cfg.get("backbone"))
        self.decode_head = build_model(cfg.get("decode_head"))

    def forward(self, x):
        return self.decode_head(self.backbone(x))

    def to(self, device: torch_device) -> nn.Module:
        super().to(device)
        self.backbone.to(device)
        self.decode_head.to(device)
        return self
