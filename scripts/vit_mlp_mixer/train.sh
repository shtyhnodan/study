#!/usr/bin/env sh
# +-----------------------------------------------------------------------------------------+
# +--------------------------------------Base vars------------------------------------------+
# +-----------------------------------------------------------------------------------------+
epochs=120
batch=8
lr=5e-4
use_background="True"
vscp="False"
use_hnm="True"
hnm_confidence=0.8
hnm_multiplier=1.0
use_rnm="True"
rnm_multiplier=1.0
config_name="vit-mlpmixer-hamhead"
# Optimizer decay
decay=0
# Learning rate scheduler
lr_scheduler='{"type": "CosineAnnealingLR", "T_max": 120, "eta_min": 1e-6, "last_epoch": -1}'
#lr_scheduler='{"type": "ReduceLROnPlateau", "mode": "min", "factor": 0.7, "patience": 5}'
#lr_scheduler='{"type": "CosineAnnealingWarmRestarts", "T_0": 20, "T_mult": 2, "eta_min": 1e-6, "last_epoch": -1}'
# Loss
#combined_loss='[
#  {
#    "type": "FocalLoss",
#    "mode": "multiclass",
#    "gamma": 2.0,
#    "reduction": "None",
#    "ignore_index": -1
#  },
#  {
#    "type": "DiceLoss",
#    "mode": "multiclass",
#    "smooth": 1e-6,
#    "reduction": "None",
#    "ignore_index": -1
#  }
#]'
#combined_loss='[
#  {
#    "type": "FocalLoss",
#    "mode": "multiclass",
#    "gamma": 2.0,
#    "reduction": "none"
#  }
#]'
#combined_loss_weights='{"FocalLoss": 0.5, "DiceLoss": 0.5}'
#combined_loss_weights='{"FocalLoss": 1.0}'
list_run_name=()
list_model_params=()
list_batch_sizes=()
# +-----------------------------------------------------------------------------------------+
# +-------------------------------------Experiments-----------------------------------------+
# +-----------------------------------------------------------------------------------------+
list_batch_sizes+=(8)
list_run_name+=("vit-mlpmixer-ex-21 (norm + skip-connection)")
list_model_params+=('{
  "backbone": {
    "num_heads": 1,
    "use_attention_key": false,
    "use_attention_value": false,
    "use_attentions": [true, false, false, false],
    "act_layer": {
      "type": "TReLU",
      "r1": 1.0,
      "r2": 0.01
    }
  },
  "decode_head": {
    "act_cfg": {
      "type": "TReLU",
      "r1": 1.0,
      "r2": 0.01
    },
    "num_classes": 16
  }
}')
#list_batch_sizes+=(8)
#list_run_name+=("vit-mlpmixer-ex-13 (norm + skip-connection)")
#list_model_params+=('{
#  "backbone": {
#    "num_heads": 1,
#    "use_attention_key": false,
#    "use_attention_value": true,
#    "use_attentions": [true, false, false, false],
#    "act_layer": {
#      "type": "TReLU",
#      "r1": 1.0,
#      "r2": 0.01
#    }
#  },
#  "decode_head": {
#    "act_cfg": {
#      "type": "TReLU",
#      "r1": 1.0,
#      "r2": 0.01
#    }
#  }
#}')
#list_batch_sizes+=(8)
#list_run_name+=("vit-mlpmixer-ex-14 (norm + skip-connection)")
#list_model_params+=('{
#  "backbone": {
#    "num_heads": 1,
#    "use_attention_key": false,
#    "use_attention_value": false,
#    "use_attentions": [true, false, false, false],
#    "act_layer": {
#      "type": "TReLU",
#      "r1": 1.0,
#      "r2": 0.01
#    }
#  },
#  "decode_head": {
#    "act_cfg": {
#      "type": "TReLU",
#      "r1": 1.0,
#      "r2": 0.01
#    }
#  }
#}')
#list_batch_sizes+=(6)
#list_run_name+=("vit-mlpmixer-ex-14 (norm + skip-connection)")
#list_model_params+=('{
#  "backbone": {
#    "num_heads": 2,
#    "use_attention_key": true,
#    "use_attention_value": true,
#    "use_attentions": [true, false, false, false],
#    "act_layer": {
#      "type": "TReLU",
#      "r1": 1.0,
#      "r2": 0.01
#    }
#  },
#  "decode_head": {
#    "act_cfg": {
#      "type": "TReLU",
#      "r1": 1.0,
#      "r2": 0.01
#    }
#  }
#}')
# +-----------------------------------------------------------------------------------------+
# +-------------------------------------Run code--------------------------------------------+
# +-----------------------------------------------------------------------------------------+
length=${#list_run_name[@]}
for ((i=0; i<$length; i++)); do
    batch_size=${list_batch_sizes[$i]}
    run_name=${list_run_name[$i]}
    model_params=${list_model_params[$i]}
    uv run python -m src.train \
      --epochs=$epochs \
      --use_background=$use_background \
      --vscp=$vscp \
      --use_hnm=$use_hnm \
      --hnm_confidence=$hnm_confidence \
      --hnm_multiplier=$hnm_multiplier \
      --use_rnm=$use_rnm \
      --rnm_multiplier=$rnm_multiplier \
      --batch=$batch_size \
      --config_name=$config_name \
      --decay=$decay \
      --lr=$lr \
      --lr_scheduler="$lr_scheduler" \
      --run_name="$run_name" \
      --model_params="$model_params" #\
#      --combined_loss="$combined_loss" \
#      --combined_loss_weights="$combined_loss_weights"
done
