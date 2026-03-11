from typing import Any, Dict


def update_model_cfg(cfg: Dict[str, Any], new_info: Dict[str, Any], is_copy: bool = True) -> Dict[str, Any]:
    cfg_ = cfg.copy() if is_copy else cfg
    for k, v in new_info.items():
        if k not in cfg_:
            cfg_[k] = v
        else:
            if isinstance(v, dict):
                cfg_[k] = update_model_cfg(cfg=cfg_[k], new_info=v, is_copy=False)
            else:
                cfg_[k] = v
    return cfg_
