from dataclasses import dataclass
from typing import Any, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.custom.layers.custom_conv_module import ConvModule
from src.models.decode_heads.decode_head import BaseDecodeHead
from src.models.registry import MODELS


class _MatrixDecomposition2DBase(nn.Module):
    def __init__(self, args: Dict[str, Any] = None) -> None:
        super().__init__()
        args = args or dict()
        self.spatial: bool = args.setdefault("SPATIAL", True)

        self.S: int = args.setdefault("MD_S", 1)
        self.D: int = args.setdefault("MD_D", 512)
        self.R: int = args.setdefault("MD_R", 64)

        self.train_steps: int = args.setdefault("TRAIN_STEPS", 6)
        self.eval_steps: int = args.setdefault("EVAL_STEPS", 7)

        self.inv_t: int = args.setdefault("INV_T", 100)
        self.eta: float = args.setdefault("ETA", 0.9)

        self.rand_init: bool = args.setdefault("RAND_INIT", True)

    def _build_bases(self, B: int, S: int, D: int, R: int, device: torch.device = None) -> torch.Tensor:
        raise NotImplementedError

    def local_step(self, x: torch.Tensor, bases: torch.Tensor, coef: torch.Tensor) -> None:
        raise NotImplementedError

    def local_inference(self, x: torch.Tensor, bases: torch.Tensor) -> tuple:
        # (B * S, D, N)^T @ (B * S, D, R) -> (B * S, N, R)
        coef = torch.bmm(x.transpose(1, 2), bases)
        coef = F.softmax(self.inv_t * coef, dim=-1)

        steps = self.train_steps if self.training else self.eval_steps
        for _ in range(steps):
            bases, coef = self.local_step(x, bases, coef)

        return bases, coef

    def compute_coef(self, x: torch.Tensor, bases: torch.Tensor, coef: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, x: torch.Tensor, return_bases: bool = False) -> torch.Tensor:
        B, C, H, W = x.shape
        device = x.device
        # (B, C, H, W) -> (B * S, D, N)
        if self.spatial:
            D = C // self.S
            N = H * W
            x = x.view(B * self.S, D, N)
        else:
            D = H * W
            N = C // self.S
            x = x.view(B * self.S, N, D).transpose(1, 2)

        if not self.rand_init and not hasattr(self, "bases"):
            bases = self._build_bases(1, self.S, D, self.R, device=device)
            self.register_buffer("bases", bases)

        # (S, D, R) -> (B * S, D, R)
        if self.rand_init:
            bases = self._build_bases(B, self.S, D, self.R, device=device)
        else:
            bases = self.bases.repeat(B, 1, 1)

        bases, coef = self.local_inference(x, bases)

        # (B * S, N, R)
        coef = self.compute_coef(x, bases, coef)

        # (B * S, D, R) @ (B * S, N, R)^T -> (B * S, D, N)
        x = torch.bmm(bases, coef.transpose(1, 2))

        # (B * S, D, N) -> (B, C, H, W)
        if self.spatial:
            x = x.view(B, C, H, W)
        else:
            x = x.transpose(1, 2).view(B, C, H, W)

        # (B * H, D, R) -> (B, H, N, D)
        bases = bases.view(B, self.S, D, self.R)

        return x


class NMF2D(_MatrixDecomposition2DBase):
    def __init__(self, args: dict = None) -> None:
        super().__init__(args)

        self.inv_t: int = 1

    def _build_bases(self, B: int, S: int, D: int, R: int, device: torch.device = None) -> torch.Tensor:
        if device is None:
            device = torch.device("cpu")

        bases = torch.rand((B * S, D, R), device=device)
        bases = F.normalize(bases, dim=1)
        return bases

    # @torch.no_grad()
    def local_step(self, x: torch.Tensor, bases: torch.Tensor, coef: torch.Tensor) -> tuple:
        # (B * S, D, N)^T @ (B * S, D, R) -> (B * S, N, R)
        numerator = torch.bmm(x.transpose(1, 2), bases)
        # (B * S, N, R) @ [(B * S, D, R)^T @ (B * S, D, R)] -> (B * S, N, R)
        denominator = coef.bmm(bases.transpose(1, 2).bmm(bases))
        # Multiplicative Update
        coef = coef * numerator / (denominator + 1e-6)

        # (B * S, D, N) @ (B * S, N, R) -> (B * S, D, R)
        numerator = torch.bmm(x, coef)
        # (B * S, D, R) @ [(B * S, N, R)^T @ (B * S, N, R)] -> (B * S, D, R)
        denominator = bases.bmm(coef.transpose(1, 2).bmm(coef))
        # Multiplicative Update
        bases = bases * numerator / (denominator + 1e-6)

        return bases, coef

    def compute_coef(self, x: torch.Tensor, bases: torch.Tensor, coef: torch.Tensor) -> torch.Tensor:
        # (B * S, D, N)^T @ (B * S, D, R) -> (B * S, N, R)
        numerator = torch.bmm(x.transpose(1, 2), bases)
        # (B * S, N, R) @ (B * S, D, R)^T @ (B * S, D, R) -> (B * S, N, R)
        denominator = coef.bmm(bases.transpose(1, 2).bmm(bases))
        # multiplication update
        coef = coef * numerator / (denominator + 1e-6)

        return coef


class Hamburger(nn.Module):
    def __init__(
        self,
        ham_channels: int = 512,
        ham_kwargs: dict = None,
        norm_cfg=None,
        **kwargs,
    ) -> None:
        super().__init__()

        self.ham_in = ConvModule(
            ham_channels,
            ham_channels,
            1,
            norm_cfg=None,
            act_cfg=None,
        )

        self.ham = NMF2D(ham_kwargs)

        self.ham_out = ConvModule(
            ham_channels,
            ham_channels,
            1,
            norm_cfg=norm_cfg,
            act_cfg=None,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        enjoy = self.ham_in(x)
        enjoy = F.relu(enjoy, inplace=True)
        enjoy = self.ham(enjoy)
        enjoy = self.ham_out(enjoy)
        ham = F.relu(x + enjoy, inplace=True)

        return ham


@MODELS.register_module
class LightHamHead(BaseDecodeHead):
    """Is Attention Better Than Matrix Decomposition?
    This head is the implementation of `HamNet
    <https://arxiv.org/abs/2109.04553>`_.
    Args:
        ham_channels (int): input channels for Hamburger.
        ham_kwargs (int): kwagrs for Ham.
    """

    def __init__(
        self,
        ham_channels: int = 512,
        ham_kwargs: dict = None,
        norm_cfg: dict = None,
        **kwargs,
    ) -> None:
        super(LightHamHead, self).__init__(
            input_transform="multiple_select",
            norm_cfg=norm_cfg,
            **kwargs,
        )
        self.ham_channels = ham_channels

        self.squeeze = ConvModule(
            sum(self.in_channels),
            self.ham_channels,
            1,
            conv_cfg=None,
            norm_cfg=None,
            act_cfg=kwargs.get("act_cfg"),
        )

        self.hamburger = Hamburger(ham_channels, ham_kwargs, **kwargs)

        self.align = ConvModule(
            self.ham_channels,
            self.channels,
            1,
            conv_cfg=self.conv_cfg,
            norm_cfg=self.norm_cfg,
            act_cfg=self.act_cfg,
        )

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        """Forward function."""
        inputs = self._transform_inputs(inputs)

        inputs = [
            resize(
                level,
                size=inputs[0].shape[2:],
                interpolation="bilinear",
                # align_corners=self.align_corners
            )
            for level in inputs
        ]

        inputs = torch.cat(inputs, dim=1)
        x = self.squeeze(inputs)
        x = self.hamburger(x)
        output = self.align(x)
        output = self.cls_seg(output)
        return output


@dataclass(frozen=True)
class Resampling:
    NEAREST: str = "nearest"
    BOX: str = "bilinear"
    BILINEAR: str = "bilinear"
    LANCZOS: str = "lanczos"
    HAMMING: str = "hamming"
    BICUBIC: str = "bicubic"


interpolation_map = {
    Resampling.NEAREST: 0,
    Resampling.LANCZOS: 1,
    Resampling.BILINEAR: 2,
    Resampling.BICUBIC: 3,
    Resampling.BOX: 4,
    Resampling.HAMMING: 5,
}


def resize(input: torch.Tensor, size: int, interpolation: str = "bilinear") -> torch.Tensor:
    return F.interpolate(input=input, size=size, mode=interpolation)
