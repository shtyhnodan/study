from math import sqrt
from typing import Any, Dict, List

import torch.nn as nn
from einops.layers.torch import Rearrange
from timm.layers import DropPath

from src.models.custom.activations import build_act_layer
from src.models.registry import MODELS


@MODELS.register_module
class SAMLPMixer(nn.Module):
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
                act_layer=act_layer,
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


class AttentionModule(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv0 = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)
        self.conv0_1 = nn.Conv2d(dim, dim, (1, 7), padding=(0, 3), groups=dim)
        self.conv0_2 = nn.Conv2d(dim, dim, (7, 1), padding=(3, 0), groups=dim)

        self.conv1_1 = nn.Conv2d(dim, dim, (1, 11), padding=(0, 5), groups=dim)
        self.conv1_2 = nn.Conv2d(dim, dim, (11, 1), padding=(5, 0), groups=dim)

        self.conv2_1 = nn.Conv2d(dim, dim, (1, 21), padding=(0, 10), groups=dim)
        self.conv2_2 = nn.Conv2d(dim, dim, (21, 1), padding=(10, 0), groups=dim)
        self.conv3 = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        u = x.clone()
        attn = self.conv0(x)

        attn_0 = self.conv0_1(attn)
        attn_0 = self.conv0_2(attn_0)

        attn_1 = self.conv1_1(attn)
        attn_1 = self.conv1_2(attn_1)

        attn_2 = self.conv2_1(attn)
        attn_2 = self.conv2_2(attn_2)
        attn = attn + attn_0 + attn_1 + attn_2

        attn = self.conv3(attn)

        return attn * u


class SpatialAttention(nn.Module):
    def __init__(self, d_model, act_layer=dict(type="GELU")):
        super().__init__()
        self.d_model = d_model
        self.proj_1 = nn.Conv2d(d_model, d_model, 1)
        self.activation = build_act_layer(act_layer=act_layer)
        self.spatial_gating_unit = AttentionModule(d_model)
        self.proj_2 = nn.Conv2d(d_model, d_model, 1)

    def forward(self, x):
        shorcut = x.clone()
        x = self.proj_1(x)
        x = self.activation(x)
        x = self.spatial_gating_unit(x)
        x = self.proj_2(x)
        x = x + shorcut
        return x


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
        act_layer: Dict[str, Any] = dict(type="GELU"),
    ):
        """
        MLPMixerBlock with Spatial Attention Block before patching
        Args:
            in_channels:
            img_size:
            patch_size:
            hidden_size:
            hidden_s:
            hidden_s_factor:
            hidden_c:
            num_layers:
            drop_p:
            act_layer:
        """
        super().__init__()
        num_patches = (img_size // patch_size) * (img_size // patch_size)
        # (b, c, h, w) -> (b, d, h//p, w//p) -> (b, h//p*w//p, d)
        self.spatial_attention = SpatialAttention(in_channels, act_layer=act_layer)
        self.patch_emb = nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=in_channels * 2, kernel_size=1),
            build_act_layer(act_layer),
            nn.Conv2d(in_channels * 2, out_channels=hidden_size, kernel_size=patch_size, stride=patch_size),
            Rearrange("b d h w -> b (h w) d"),
        )
        hidden_s_values = self._set_hidden_s(num_layers=num_layers, hidden_s=hidden_s, hidden_s_factor=hidden_s_factor)
        self.mixer_layers = nn.Sequential(
            *[
                MixerLayer(
                    num_patches=num_patches,
                    hidden_size=hidden_size,
                    hidden_s=hidden_s_value,
                    hidden_c=hidden_c,
                    drop_p=drop_p,
                    act_layer=act_layer,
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
        out = self.spatial_attention(x)
        out = self.patch_emb(out)
        out = self.ln(out)
        out = self.mixer_layers(out)
        return out


class MixerLayer(nn.Module):
    def __init__(
        self, num_patches, hidden_size, hidden_s, hidden_c, drop_p, act_layer: Dict[str, Any] = dict(type="GELU")
    ):
        super(MixerLayer, self).__init__()
        self.mlp1 = MLP1(num_patches, hidden_s, hidden_size, drop_p, act_layer)
        self.mlp2 = MLP2(hidden_size, hidden_c, drop_p, act_layer)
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
    def __init__(self, num_patches, hidden_s, hidden_size, drop_p, act_layer: Dict[str, Any] = dict(type="GELU")):
        super(MLP1, self).__init__()
        self.ln = nn.LayerNorm(hidden_size)
        self.fc1 = nn.Conv1d(num_patches, hidden_s, kernel_size=1)
        self.do1 = DropPath(drop_prob=drop_p)
        self.fc2 = nn.Conv1d(hidden_s, num_patches, kernel_size=1)
        self.do2 = DropPath(drop_prob=drop_p)
        self.act = build_act_layer(act_layer)

    def forward(self, x):
        out = self.do1(self.act(self.fc1(self.ln(x))))
        out = self.do2(self.fc2(out))
        return out + x


class MLP2(nn.Module):
    def __init__(self, hidden_size, hidden_c, drop_p, act_layer: Dict[str, Any] = dict(type="GELU")):
        super(MLP2, self).__init__()
        self.ln = nn.LayerNorm(hidden_size)
        self.fc1 = nn.Linear(hidden_size, hidden_c)
        self.do1 = nn.Dropout(p=drop_p)
        self.fc2 = nn.Linear(hidden_c, hidden_size)
        self.do2 = nn.Dropout(p=drop_p)
        self.act = build_act_layer(act_layer)

    def forward(self, x):
        out = self.do1(self.act(self.fc1(self.ln(x))))
        out = self.do2(self.fc2(out))
        return out + x
