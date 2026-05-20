from typing import Any, Dict

import mlflow


def update_model_cfg(cfg: Dict[str, Any], new_info: Dict[str, Any], is_copy: bool = True) -> Dict[str, Any]:
    """Update configuration dict with new information.

    Args:
        cfg: Base configuration dictionary
        new_info: Dictionary containing values to update/add
        is_copy: If True, makes a copy of cfg before modifying

    Returns:
        Updated configuration dictionary
    """
    cfg_ = cfg.copy() if is_copy else cfg
    for k, v in new_info.items():
        if k not in cfg_:
            cfg_[k] = v
        else:
            if isinstance(v, Dict):
                cfg_[k] = update_model_cfg(cfg=cfg_[k], new_info=v, is_copy=False)
            else:
                cfg_[k] = v
    return cfg_


def mlflow_log_model_params(model_params: Dict[str, Any], start_key: str = None) -> None:
    """Logs model parameters to MLflow, supporting nested dictionaries.

    Args:
        model_params: Dictionary of model parameters to log.
                     Keys are parameter names, values can be primitive types
                     or dictionaries (will be recursively processed).
        start_key: Starting key prefix for nested parameters. Used during
                   recursive logging.

    Returns:
        None
    """
    for key, value in model_params.items():
        if isinstance(value, Dict):
            mlflow_log_model_params(value, start_key=f"{start_key}.{key}" if start_key else key)
        else:
            new_key = f"{start_key}.{key}" if start_key else key
            mlflow.log_param(new_key, value)
