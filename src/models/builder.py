from typing import Any, Dict

from torch import nn

from src.models.registry import MODELS
from src.models.registry.registry import Registry


def build_from_cfg(cfg: Dict[str, Any], registry: Registry, **default_args) -> nn.Module:
    """Build model from config dict.

    Args:
        cfg: Dictionary containing 'type' (class name) and other kwargs.
        registry: Registry instance to look up the class.
        **default_args: Additional default arguments to merge with cfg.

    Returns:
        Instantiated nn.Module.

    Raises:
        TypeError: If cfg is not a dict.
        KeyError: If 'type' is missing from cfg or class not in registry.
    """
    if not isinstance(cfg, dict):
        raise TypeError(f"type(cfg)={type(cfg)} must be a dict")
    if "type" not in cfg:
        raise KeyError("'type' is required key in cfg (class name)")

    args = cfg.copy()
    obj_type = args.pop("type")
    for key, value in default_args.items():
        args.setdefault(key, value)

    obj_cls = registry.get(obj_type)
    return obj_cls(**args)


def build_model(model_config: Dict[str, Any]) -> nn.Module:
    """Build model from a configuration dictionary using the MODELS registry.

    Args:
        model_config: Dict with 'type' key pointing to a registered model class.

    Returns:
        Instantiated nn.Module.
    """
    return build_from_cfg(cfg=model_config, registry=MODELS)
