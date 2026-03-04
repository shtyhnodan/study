from math import sqrt
from typing import List

import torch
import torch.nn as nn
from einops import rearrange
from einops.layers.torch import Rearrange
from timm.layers import DropPath

from models.custom.activations import build_act_layer
from models.registry import MODELS


@MODELS.register_module
class ASMLPMixer(nn.Module):
    def __init__(
        self,
        in_channels=[3],
        img_sizes=[32],
        patch_sizes=[4],
        hidden_sizes=[512],
        hidden_c=2048,
        num_layers=[8],
        drop_p=0.0,
        act_layer=dict(type="GELU"),
        groups: int = 3,
        h_shift_sizes: List[int] = None,
        v_shift_sizes: List[int] = None,
        list_dilations: List[List[int]] = None,
        use_local_conv: bool = True,
    ):
        super().__init__()
        self.block_patch_emb, self.block_mixer_layers, self.block_ln = [], [], []
        self.blocks = nn.ModuleList()
        self.h_shift_sizes = h_shift_sizes if h_shift_sizes is not None else [1, 0, 0]
        self.v_shift_sizes = v_shift_sizes if v_shift_sizes is not None else [0, 0, 1]
        self.list_dilations = list_dilations if list_dilations else [[1, 1, 2, 2, 3, 3, 4, 4]]
        off_act = build_act_layer(act_layer)
        for img_size, patch_size, hidden_size, in_channel, layers, dilations in zip(
            img_sizes, patch_sizes, hidden_sizes, in_channels, num_layers, list_dilations
        ):
            mixer_block = MLPMixerBlock(
                in_channels=in_channel,
                img_size=img_size,
                patch_size=patch_size,
                hidden_size=hidden_size,
                hidden_c=hidden_c,
                num_layers=layers,
                drop_p=drop_p,
                off_act=off_act,
                groups=groups,
                use_local_conv=use_local_conv,
                h_shift_sizes=h_shift_sizes,
                v_shift_sizes=v_shift_sizes,
                dilations=dilations,
            )
            self.blocks.append(mixer_block)

    def forward(self, x):
        outs = []
        for block in self.blocks:
            x = block(x)
            h = w = int(sqrt(x.shape[1]))
            x = x.reshape(x.shape[0], h, w, -1).permute(0, 3, 1, 2).contiguous()
            outs.append(x)
        return outs


class MLPMixerBlock(nn.Module):
    def __init__(
        self,
        in_channels=3,
        img_size=32,
        patch_size=4,
        hidden_size=512,
        hidden_c=2048,
        num_layers=8,
        drop_p=0.0,
        groups: int = 3,
        off_act: nn.Module = None,
        use_local_conv: bool = True,
        h_shift_sizes: List[int] = None,
        v_shift_sizes: List[int] = None,
        dilations: List[int] = None,
    ):
        super().__init__()
        self.h_shift_sizes = h_shift_sizes if h_shift_sizes is not None else [1, 0, 0]
        self.v_shift_sizes = v_shift_sizes if v_shift_sizes is not None else [0, 0, 1]
        self.dilations = dilations if dilations else [1, 1, 2, 2, 3, 3, 4, 4]
        num_patches = (img_size // patch_size) * (img_size // patch_size)
        # (b, c, h, w) -> (b, d, h//p, w//p) -> (b, h//p*w//p, d)
        self.patch_emb = nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=in_channels * 2, kernel_size=1),
            off_act,
            nn.Conv2d(in_channels * 2, out_channels=hidden_size, kernel_size=patch_size, stride=patch_size),
            Rearrange("b d h w -> b (h w) d"),
        )
        self.mixer_layers = nn.ModuleList()
        mlp_ratio = hidden_c / hidden_size
        for i in range(num_layers):
            block = ASMLPBlock(
                in_channels=hidden_size,
                num_patches=num_patches,
                groups=groups,
                h_shift_sizes=self.h_shift_sizes,
                v_shift_sizes=self.v_shift_sizes,
                dilation=self.dilations[i],
                mlp_ratio=mlp_ratio,
                drop_path=drop_p * (i / (num_layers - 1)) if drop_p > 0 else 0.0,
                use_local_conv=use_local_conv,
                off_act=off_act,
            )
            self.mixer_layers.append(block)
        self.ln = nn.LayerNorm(hidden_size)

    def forward(self, x):
        out = self.patch_emb(x)
        out = self.ln(out)
        for block in self.mixer_layers:
            out = block(out)
        return out


class ASMLPBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_patches: int,
        groups: int,
        h_shift_sizes: List[int],
        v_shift_sizes: List[int],
        dilation: int = 1,
        mlp_ratio: float = 4.0,
        drop_path=0.0,
        use_local_conv: bool = True,
        off_act: nn.Module = None,
    ):
        super(ASMLPBlock, self).__init__()
        self.num_patches = num_patches
        self.height = self.width = int(sqrt(num_patches))
        self.use_local_conv = use_local_conv
        self.ln = nn.LayerNorm(in_channels)
        self.axial_shift = AxialShift(
            in_channels=in_channels,
            groups=groups,
            h_shift_sizes=h_shift_sizes,
            v_shift_sizes=v_shift_sizes,
            dilation=dilation,
        )
        if use_local_conv:
            self.local_conv = nn.Conv2d(
                in_channels=in_channels, out_channels=in_channels, kernel_size=3, padding=1, groups=in_channels
            )
        else:
            self.local_conv = nn.Identity()
        self.ln_dim = nn.LayerNorm(in_channels)
        hidden_dim = int(in_channels * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            off_act,
            nn.Linear(hidden_dim, in_channels),
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H = W = self.height
        shortcut = x
        x = self.ln(x)
        # From B(HW)C to BCHW
        x_spatial = rearrange(x, pattern="b (h w) d -> b d h w", h=H, w=W)
        # Axial shift
        x_shift = self.axial_shift(x_spatial)
        # Local convolutional
        x_shift = self.local_conv(x_shift)
        # From BCHW to B(HW)C
        x = rearrange(x_shift, pattern="b d h w -> b (h w) d")
        x = shortcut + self.drop_path(x)
        shortcut = x
        x = self.ln_dim(x)
        x = self.mlp(x)
        x = shortcut + self.drop_path(x)
        return x


class AxialShift(nn.Module):
    def __init__(
        self, in_channels: int, groups: int, h_shift_sizes: List[int], v_shift_sizes: List[int], dilation: int = 1
    ):
        """
        channels: number of channels
        groups: number of groups
        shift_sizes:  [0, 1, -1] for 3 groups
        """
        super().__init__()
        self.in_channels = in_channels
        self.group_size = self._group_size(dim=in_channels, groups=groups)
        self.h_shift_sizes = [item * dilation for item in h_shift_sizes]
        self.v_shift_sizes = [item * dilation for item in v_shift_sizes]
        self.linear = nn.Conv2d(in_channels=in_channels, out_channels=in_channels, kernel_size=1, bias=False)

    @staticmethod
    def _group_size(dim: int, groups: int) -> List[int]:
        group_c = dim // groups
        if dim - group_c * groups != 0:
            group_c += 1
        result = [min(group_c * i, dim) for i in range(groups + 1)]
        return result

    def _shift(self, x: torch.Tensor, dims: int, shifts: List[int]) -> torch.Tensor:
        """
        dims == 3 use from BCHW, where 3 is W
        first-channels-group - no any shifts
        second-channels-group - right-shift
        third-channels-group - left-shift
        """
        result = torch.zeros_like(x)
        for i, shift in enumerate(shifts):
            result[:, self.group_size[i] : self.group_size[i + 1], :, :] = torch.roll(
                x[:, self.group_size[i] : self.group_size[i + 1], :, :], shifts=shift, dims=dims
            )
        return result

    def forward(self, x):
        h_shift = self._shift(x, dims=3, shifts=self.h_shift_sizes)
        v_shift = self._shift(x, dims=2, shifts=self.v_shift_sizes)
        out = self.linear(h_shift) + self.linear(v_shift)
        return out
