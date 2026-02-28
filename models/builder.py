from typing import Any, Dict

from torch import nn

from models.registry import MODELS
from models.registry.registry import Registry


def build_from_cfg(cfg: Dict[str, Any], registry: Registry, **default_args) -> nn.Module:
    """Build model from config dict."""
    if not isinstance(cfg, dict):
        raise TypeError(f"type(cfg)={type(cfg)} must be a dict")
    if "type" not in cfg:
        raise KeyError("type is required key in cfg (class name)")

    args = cfg.copy()
    obj_type = args.pop("type")
    for key, value in default_args.items():
        args.setdefault(key, value)

    obj_cls = registry.get(obj_type)
    return obj_cls(**args)


def build_model(model_config: Dict[str, Any]) -> nn.Module:
    return build_from_cfg(cfg=model_config, registry=MODELS)
