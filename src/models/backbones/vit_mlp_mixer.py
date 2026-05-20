import math
from math import sqrt
from typing import Any, Dict, List

import torch
import torch.nn as nn
from einops.layers.torch import Rearrange
from timm.layers import DropPath

from src.models.custom.activations import build_act_layer
from src.models.registry import MODELS


@MODELS.register_module
class VITMLPMixer(nn.Module):
    def __init__(
        self,
        in_channels=[3],
        img_sizes=[32],
        patch_sizes=[4],
        hidden_sizes=[512],
        num_heads=8,
        use_attention_key=True,
        use_attention_value=True,
        use_attentions=[True],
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
        for img_size, patch_size, hidden_size, in_channel, layers, use_attention in zip(
            img_sizes, patch_sizes, hidden_sizes, in_channels, num_layers, use_attentions
        ):
            mixer_block = MLPMixerBlock(
                in_channels=in_channel,
                img_size=img_size,
                patch_size=patch_size,
                hidden_size=hidden_size,
                num_heads=num_heads,
                hidden_s=hidden_s,
                hidden_s_factor=hidden_s_factor,
                hidden_c=hidden_c,
                num_layers=layers,
                drop_p=drop_p,
                act_layer=act_layer,
                use_key=use_attention_key,
                use_value=use_attention_value,
                use_attention=use_attention,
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


class Attention(nn.Module):
    def __init__(
        self, num_heads: int, hidden_size: int, drop_p: float = 0.0, use_key: bool = True, use_value: bool = True
    ):
        super(Attention, self).__init__()
        self.num_attention_heads = num_heads
        self.use_key = use_key
        self.use_value = use_value
        self.attention_head_size = int(hidden_size / self.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = nn.Linear(hidden_size, self.all_head_size)
        self.key = nn.Linear(hidden_size, self.all_head_size)
        self.value = nn.Linear(hidden_size, self.all_head_size)

        self.out = nn.Linear(hidden_size, hidden_size)
        self.attn_dropout = nn.Dropout(drop_p)
        self.proj_dropout = nn.Dropout(drop_p)

        self.softmax = nn.Softmax(dim=-1)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, hidden_states):
        mixed_query_layer = self.query(hidden_states)
        query_layer = self.transpose_for_scores(mixed_query_layer)

        if self.use_key:
            mixed_key_layer = self.key(hidden_states)
            key_layer = self.transpose_for_scores(mixed_key_layer)
            attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        else:
            attention_scores = torch.matmul(query_layer, query_layer.transpose(-1, -2))

        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        attention_probs = self.softmax(attention_scores)
        attention_probs = self.attn_dropout(attention_probs)

        if self.use_value:
            mixed_value_layer = self.value(hidden_states)
            value_layer = self.transpose_for_scores(mixed_value_layer)
        else:
            value_layer = self.transpose_for_scores(hidden_states)

        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        attention_output = self.out(context_layer)
        attention_output = self.proj_dropout(attention_output)
        return attention_output


class MLPMixerBlock(nn.Module):
    def __init__(
        self,
        in_channels=3,
        img_size=32,
        patch_size=4,
        hidden_size=512,
        num_heads=8,
        use_key=True,
        use_value=True,
        use_attention=True,
        hidden_s=256,
        hidden_s_factor=1.0,
        hidden_c=2048,
        num_layers=8,
        drop_p=0.0,
        act_layer: Dict[str, Any] = dict(type="GELU"),
    ):
        super().__init__()
        self.use_attention = use_attention
        num_patches = (img_size // patch_size) * (img_size // patch_size)
        # (b, c, h, w) -> (b, d, h//p, w//p) -> (b, h//p*w//p, d)
        self.patch_emb = nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=in_channels * 2, kernel_size=1),
            build_act_layer(act_layer),
            nn.Conv2d(in_channels * 2, out_channels=hidden_size, kernel_size=patch_size, stride=patch_size),
            Rearrange("b d h w -> b (h w) d"),
        )
        self.attention = Attention(
            num_heads=num_heads, hidden_size=hidden_size, drop_p=drop_p, use_key=use_key, use_value=use_value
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
        out = self.patch_emb(x)
        out = self.ln(out)
        if self.use_attention:
            att_out = self.attention(out)
            out = out + att_out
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
