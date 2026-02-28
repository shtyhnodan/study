from math import sqrt
from typing import List

import torch.nn as nn
import torch.nn.functional as F
from einops.layers.torch import Rearrange
from timm.layers import DropPath

from models.custom.activations import TReLU
from models.registry import MODELS


def build_act_layer(act_layer) -> nn.Module:
    if act_layer["type"] == "GELU":
        return nn.GELU()
    elif act_layer["type"] == "TReLU":
        return TReLU(r1=act_layer.get("r1"), r2=act_layer.get("r2"))
    else:
        raise NotImplementedError("Module '{}' is not found".format(act_layer["type"]))


@MODELS.register_module
class MLPMixer(nn.Module):
    def __init__(
        self,
        in_channels=[3],
        img_sizes=[32],
        patch_sizes=[4],
        hidden_sizes=[512],
        hidden_s=256,
        hidden_s_factor=1.0,
        hidden_c=2048,
        num_layers=[8],
        drop_p=0.0,
        act_layer=dict(type="GELU"),
    ):
        super().__init__()
        self.block_patch_emb, self.block_mixer_layers, self.block_ln = [], [], []
        self.blocks = nn.ModuleList()
        off_act = build_act_layer(act_layer)
        for img_size, patch_size, hidden_size, in_channel, layers in zip(
            img_sizes, patch_sizes, hidden_sizes, in_channels, num_layers
        ):
            mixer_block = MLPMixerBlock(
                in_channels=in_channel,
                img_size=img_size,
                patch_size=patch_size,
                hidden_size=hidden_size,
                hidden_s=hidden_s,
                hidden_s_factor=hidden_s_factor,
                hidden_c=hidden_c,
                num_layers=layers,
                drop_p=drop_p,
                off_act=off_act,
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
        hidden_s=256,
        hidden_s_factor=1.0,
        hidden_c=2048,
        num_layers=8,
        drop_p=0.0,
        off_act: nn.Module = None,
    ):
        super().__init__()
        num_patches = (img_size // patch_size) * (img_size // patch_size)
        # (b, c, h, w) -> (b, d, h//p, w//p) -> (b, h//p*w//p, d)
        self.patch_emb = nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=in_channels * 2, kernel_size=1),
            off_act,
            nn.Conv2d(in_channels * 2, out_channels=hidden_size, kernel_size=patch_size, stride=patch_size),
            Rearrange("b d h w -> b (h w) d"),
        )
        # self.patch_emb = nn.Sequential(
        #     nn.Conv2d(in_channels, hidden_size, kernel_size=patch_size, stride=patch_size),
        #     Rearrange("b d h w -> b (h w) d"),
        # )
        hidden_s_values = self._set_hidden_s(num_layers=num_layers, hidden_s=hidden_s, hidden_s_factor=hidden_s_factor)
        self.mixer_layers = nn.Sequential(
            *[
                MixerLayer(
                    num_patches=num_patches,
                    hidden_size=hidden_size,
                    hidden_s=hidden_s_value,
                    hidden_c=hidden_c,
                    drop_p=drop_p,
                    off_act=off_act,
                )
                for hidden_s_value in hidden_s_values
            ]
        )
        self.ln = nn.LayerNorm(hidden_size)

    @staticmethod
    def _set_hidden_s(num_layers: int, hidden_s: int, hidden_s_factor: float) -> List[int]:
        result = []
        current_hidden_s = hidden_s
        for _ in range(num_layers):
            result.append(current_hidden_s)
            current_hidden_s = int(hidden_s_factor * current_hidden_s)
        return result

    def forward(self, x):
        out = self.patch_emb(x)
        out = self.ln(out)
        out = self.mixer_layers(out)
        return out


class MixerLayer(nn.Module):
    def __init__(self, num_patches, hidden_size, hidden_s, hidden_c, drop_p, off_act: nn.Module = None):
        super(MixerLayer, self).__init__()
        self.mlp1 = MLP1(num_patches, hidden_s, hidden_size, drop_p, off_act)
        self.mlp2 = MLP2(hidden_size, hidden_c, drop_p, off_act)
        self.local_conv = nn.Conv2d(hidden_size, hidden_size, kernel_size=3, padding=1, groups=hidden_size)

    def forward(self, x):
        batch, num_patches, channels = x.shape
        height = width = int(sqrt(num_patches))
        out = self.mlp1(x)
        local_feat = out.transpose(1, 2).reshape(batch, channels, height, width)
        local_feat = self.local_conv(local_feat)
        out = local_feat.flatten(2).transpose(1, 2)
        out = self.mlp2(x + out)
        return out


class MLP1(nn.Module):
    def __init__(self, num_patches, hidden_s, hidden_size, drop_p, off_act: nn.Module = None):
        super(MLP1, self).__init__()
        self.ln = nn.LayerNorm(hidden_size)
        self.fc1 = nn.Conv1d(num_patches, hidden_s, kernel_size=1)
        self.do1 = DropPath(drop_prob=drop_p)
        self.fc2 = nn.Conv1d(hidden_s, num_patches, kernel_size=1)
        self.do2 = DropPath(drop_prob=drop_p)
        self.act = F.gelu if not off_act else lambda x: x

    def forward(self, x):
        out = self.do1(self.act(self.fc1(self.ln(x))))
        out = self.do2(self.fc2(out))
        return out + x


class MLP2(nn.Module):
    def __init__(self, hidden_size, hidden_c, drop_p, off_act: nn.Module = None):
        super(MLP2, self).__init__()
        self.ln = nn.LayerNorm(hidden_size)
        self.fc1 = nn.Linear(hidden_size, hidden_c)
        self.do1 = nn.Dropout(p=drop_p)
        self.fc2 = nn.Linear(hidden_c, hidden_size)
        self.do2 = nn.Dropout(p=drop_p)
        self.act = F.gelu if not off_act else lambda x: x

    def forward(self, x):
        out = self.do1(self.act(self.fc1(self.ln(x))))
        out = self.do2(self.fc2(out))
        return out + x
