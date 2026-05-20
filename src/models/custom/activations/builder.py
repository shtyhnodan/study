from torch import nn

from src.models.custom.activations.trelu import TReLU


def build_act_layer(act_layer) -> nn.Module:
    act_layer_ = act_layer.copy()
    layer_type = act_layer_.pop("type")
    try:
        if layer_type == "TReLU":
            return TReLU(**act_layer_)
        else:
            obj = getattr(nn, layer_type)(**act_layer_)
            return obj
    except Exception:
        raise NotImplementedError("Module '{}' is not found".format(act_layer["type"]))
