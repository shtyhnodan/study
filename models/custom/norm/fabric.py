from dataclasses import dataclass
from typing import Dict

from torch import nn

from models.custom.norm.tnorm import AdaptiveBatchNorm1d, AdaptiveBatchNorm2d


@dataclass(frozen=True)
class NormType:
    GN: str = "GN"
    SYNC_BN: str = "SyncBN"
    BATCH_NORM_2D: str = "BatchNorm2d"
    ADAPTIVE_BATCH_NORM_2D: str = "AdaptiveBatchNorm2d"
    ADAPTIVE_BATCH_NORM_1D: str = "AdaptiveBatchNorm1d"


class NormFabric(nn.Module):
    _config_map = {
        NormType.GN: nn.GroupNorm,
        NormType.SYNC_BN: nn.SyncBatchNorm,
        NormType.BATCH_NORM_2D: nn.BatchNorm2d,
        NormType.ADAPTIVE_BATCH_NORM_2D: AdaptiveBatchNorm2d,
        NormType.ADAPTIVE_BATCH_NORM_1D: AdaptiveBatchNorm1d,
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
            layer_norm = build_gn_layer(num_features=num_features, **cfg_)
        elif layer_type == NormType.ADAPTIVE_BATCH_NORM_1D:
            layer_norm = AdaptiveBatchNorm1d(num_features=num_features, **cfg_)
        elif layer_type == NormType.ADAPTIVE_BATCH_NORM_2D:
            layer_norm = AdaptiveBatchNorm2d(num_features=num_features, **cfg_)
        else:
            layer_norm = NormFabric._config_map[layer_type](num_features, **cfg_)
        if requires_grad:
            for param in layer_norm.parameters():
                param.requires_grad = requires_grad
        return layer_norm


def build_gn_layer(num_features: int, num_groups: int = 32, eps: float = 1e-5):
    """Alternative MMCV GN"""
    if num_features % num_groups != 0:
        print(f"Warning: {num_features} is not divisible by {num_groups}. Setting groups to 1.")
        num_groups = 1
    gn = nn.GroupNorm(num_groups=num_groups, num_channels=num_features, eps=eps)
    return gn
