from dataclasses import dataclass
from typing import Any, Dict

from .asmlpmixer_hamhead import model as asmlpmixer_hamhead_model
from .mlpmixer_hamhead import model as mlpmixer_hamhead_model
from .original import model as original_model
from .original_with_trelu import model as original_with_trelu_model
from .sa_mlpmixer_hamhead import model as sa_mlpmixer_hamhead_model
from .vit_mlpmixer_hamhead import model as vit_mlpmixer_hamhead_model


@dataclass(frozen=True)
class ConfigName:
    ORIGINAL = "original"
    ORIGINAL_WITH_TRELU = "original-with-trelu"
    MLP_MIXER_HAM_HEAD = "mlpmixer-hamhead"
    AS_MLP_MIXER_HAM_HEAD = "as-mlpmixer-hamhead"
    SA_MLP_MIXER_HAM_HEAD = "sa-mlpmixer-hamhead"
    VIT_MLP_MIXER_HAM_HEAD = "vit-mlpmixer-hamhead"


class ModelConfigFabric:
    _config_map = {
        ConfigName.ORIGINAL: original_model,
        ConfigName.ORIGINAL_WITH_TRELU: original_with_trelu_model,
        ConfigName.MLP_MIXER_HAM_HEAD: mlpmixer_hamhead_model,
        ConfigName.AS_MLP_MIXER_HAM_HEAD: asmlpmixer_hamhead_model,
        ConfigName.SA_MLP_MIXER_HAM_HEAD: sa_mlpmixer_hamhead_model,
        ConfigName.VIT_MLP_MIXER_HAM_HEAD: vit_mlpmixer_hamhead_model,
    }

    @staticmethod
    def create(name: str) -> Dict[str, Any]:
        if name not in ModelConfigFabric._config_map:
            raise KeyError(f"Unknown config name: {name}")
        return ModelConfigFabric._config_map[name]
