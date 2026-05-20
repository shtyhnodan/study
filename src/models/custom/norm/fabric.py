import logging
from dataclasses import dataclass
from typing import Callable, Dict

from torch import nn

from src.models.custom.norm.adaptive_bn import AdaptiveBatchNorm
from src.models.custom.norm.adaptive_gn import AdaptiveGroupNorm


@dataclass(frozen=True)
class NormType:
    GN: str = "GN"
    SYNC_BN: str = "SyncBN"
    BATCH_NORM_2D: str = "BatchNorm2d"
    ADAPTIVE_BATCH_NORM: str = "AdaptiveBatchNorm"
    ADAPTIVE_GROUP_NORM: str = "AdaptiveGroupNorm"


class NormFabric(nn.Module):
    _config_map = {
        NormType.GN: nn.GroupNorm,
        NormType.SYNC_BN: nn.SyncBatchNorm,
        NormType.BATCH_NORM_2D: nn.BatchNorm2d,
        NormType.ADAPTIVE_BATCH_NORM: AdaptiveBatchNorm,
        NormType.ADAPTIVE_GROUP_NORM: AdaptiveGroupNorm,
    }

    @staticmethod
    def build_norm_layer(cfg: Dict, num_features: int = None) -> nn.Module:
        cfg_ = cfg.copy()
        layer_type = cfg_.pop("type")
        requires_grad = cfg_.pop("requires_grad", None)
        if layer_type not in NormFabric._config_map:
            raise KeyError(
                f"Layer type {layer_type} is not supported. Supported types: {list(NormFabric._config_map.keys())}"
            )
        if layer_type == NormType.GN:
            layer_norm = build_gn_layer(num_features=num_features, cls=nn.GroupNorm, **cfg_)
        elif layer_type == NormType.ADAPTIVE_GROUP_NORM:
            layer_norm = build_gn_layer(num_features=num_features, cls=AdaptiveGroupNorm, **cfg_)
        elif layer_type == NormType.ADAPTIVE_BATCH_NORM:
            layer_norm = AdaptiveBatchNorm(num_features=num_features, **cfg_)
        else:
            layer_norm = NormFabric._config_map[layer_type](num_features, **cfg_)
        if requires_grad:
            for param in layer_norm.parameters():
                param.requires_grad = requires_grad
        return layer_norm


def build_gn_layer(num_features: int, num_groups: int = 32, eps: float = 1e-5, cls: Callable = nn.GroupNorm):
    """Alternative MMCV GN"""
    if num_features % num_groups != 0:
        logging.info(f"Warning: {num_features} is not divisible by {num_groups}. Setting groups to 1.")
        num_groups = 1
    gn = cls(num_groups=num_groups, num_channels=num_features, eps=eps)
    return gn
