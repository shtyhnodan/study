from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn

from models.custom.activations import TReLU, build_act_layer
from models.custom.norm.fabric import NormFabric


def build_padding_layer(cfg: Dict, padding: Union[int, tuple]) -> nn.Module:
    """Аналог mmcv.cnn.bricks.padding.build_padding_layer"""
    pad_type = cfg["type"]
    if pad_type == "reflect":
        return nn.ReflectionPad2d(padding)
    elif pad_type == "replicate":
        return nn.ReplicationPad2d(padding)
    else:
        raise NotImplementedError(f"Padding type {pad_type} is not supported")


def build_conv_layer(cfg: Optional[Dict], *args, **kwargs) -> nn.Module:
    """Alternative mmcv.cnn.bricks.conv.build_conv_layer"""
    return nn.Conv2d(*args, **kwargs)


def constant_init(module: nn.Module, val: float, bias: float = 0):
    if hasattr(module, "weight") and module.weight is not None:
        nn.init.constant_(module.weight, val)
    if hasattr(module, "bias") and module.bias is not None:
        nn.init.constant_(module.bias, bias)


def kaiming_init(module: nn.Module, a: float = 0, nonlinearity: str = "relu", bias: float = 0):
    if hasattr(module, "weight") and module.weight is not None:
        nn.init.kaiming_normal_(module.weight, a=a, nonlinearity=nonlinearity)
    if hasattr(module, "bias") and module.bias is not None:
        nn.init.constant_(module.bias, bias)


class ConvModule(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int, int]],
        stride: Union[int, Tuple[int, int]] = 1,
        padding: Union[int, Tuple[int, int]] = 0,
        dilation: Union[int, Tuple[int, int]] = 1,
        groups: int = 1,
        bias: Union[bool, str] = "auto",
        conv_cfg: Optional[Dict] = None,
        norm_cfg: Optional[Dict] = None,
        act_cfg: Optional[Dict] = dict(type="ReLU"),
        inplace: bool = True,
        with_spectral_norm: bool = False,
        padding_mode: str = "zeros",
        order: tuple = ("conv", "norm", "act"),
    ):
        super().__init__()
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg
        self.inplace = inplace
        self.order = order

        official_padding_mode = ["zeros", "circular"]
        self.with_explicit_padding = padding_mode not in official_padding_mode
        self.with_norm = norm_cfg is not None
        self.with_activation = act_cfg is not None

        if bias == "auto":
            bias = not self.with_norm
        self.with_bias = bias

        # Построение слоя паддинга
        if self.with_explicit_padding:
            self.padding_layer = build_padding_layer(dict(type=padding_mode), padding)

        # Построение свертки
        conv_padding = 0 if self.with_explicit_padding else padding
        self.conv = build_conv_layer(
            conv_cfg,
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=conv_padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )

        if with_spectral_norm:
            self.conv = nn.utils.spectral_norm(self.conv)

        # Построение нормализации
        if self.with_norm:
            norm_channels = out_channels if order.index("norm") > order.index("conv") else in_channels
            norm = NormFabric.build_norm_layer(cfg=norm_cfg, num_features=norm_channels)
            self.norm_name = norm._get_name()
            self.add_module(self.norm_name, norm)
        else:
            self.norm_name = None

        # Построение активации
        if self.with_activation:
            act_cfg_ = act_cfg.copy()
            if act_type := act_cfg_.get("type"):
                if act_type not in ["Tanh", "PReLU", "Sigmoid", "GELU"]:
                    act_cfg_.setdefault("inplace", inplace)
            self.activate = build_act_layer(act_cfg_)

        self.init_weights()

    @property
    def norm(self):
        return getattr(self, self.norm_name) if self.norm_name else None

    def init_weights(self):
        if not hasattr(self.conv, "init_weights"):
            nonlinearity = "relu"
            a = 0
            if self.with_activation and self.act_cfg["type"] == "LeakyReLU":
                nonlinearity = "leaky_relu"
                a = self.act_cfg.get("negative_slope", 0.01)
            kaiming_init(self.conv, a=a, nonlinearity=nonlinearity)
        if self.with_norm:
            constant_init(self.norm, 1, bias=0)

    def forward(self, x: torch.Tensor, activate: bool = True, norm: bool = True) -> torch.Tensor:
        for layer in self.order:
            if layer == "conv":
                if self.with_explicit_padding:
                    x = self.padding_layer(x)
                x = self.conv(x)
            elif layer == "norm" and norm and self.with_norm:
                x = self.norm(x)
            elif layer == "act" and activate and self.with_activation:
                x = self.activate(x)
        return x
