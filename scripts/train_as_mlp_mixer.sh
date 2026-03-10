#!/usr/bin/env sh
# +-----------------------------------------------------------------------------------------+
# +--------------------------------------Base vars------------------------------------------+
# +-----------------------------------------------------------------------------------------+
epochs=120
batch=8
config_name="as-mlpmixer-hamhead-with-trelu"
# Optimizer decay
decay=1e-4
# Learning rate scheduler
lr_scheduler='{"type": "CosineAnnealingLR", "T_max": 120, "eta_min": 1e-6, "last_epoch": -1}'
# Loss
combined_loss='[
  {
    "type": "CrossEntropyLoss",
    "weight": {
      "type": "Tensor",
      "value": [30.4733, 31.3520, 30.4733, 32.3243, 26.9870,  5.1454,  3.1206,  4.7128,
        33.1559,  7.2959,  8.6952, 23.7037, 26.0265, 31.9836, 25.7302]
    },
    "ignore_index": -1,
    "reduction": "mean"
  },
  {
    "type": "DiceLoss",
    "smooth": 1e-6,
    "ignore_index": -1
  }
]'
combined_loss_weights='{"CrossEntropyLoss": 0.5, "DiceLoss": 0.5}'
# +-----------------------------------------------------------------------------------------+
# +-------------------------------------Experiments-----------------------------------------+
# +-----------------------------------------------------------------------------------------+
list_run_name=()
list_model_params=()
# +-------------------------------------Experiment #4---------------------------------------+
list_run_name+=("as-mlpmixer-ex-4")
list_model_params+=('{
  "backbone": {
    "img_sizes": [240, 60, 30, 15],
    "patch_sizes": [4, 2, 2, 2],
    "act_layer": {
      "type": "TReLU",
      "r1": 1.0,
      "r2": 0.01
    },
    "hidden_c": 128,
    "num_layers": [3, 4, 6, 3],
    "list_dilations": [
      [1, 1, 1],
      [1, 1, 1, 1],
      [1, 1, 1, 1, 1, 1],
      [1, 1, 1]
    ]
  },
  "decode_head": {
    "act_cfg": {
      "type": "TReLU",
      "r1": 1.0,
      "r2": 0.01
    }
  }
}')
# +-------------------------------------Experiment #5---------------------------------------+
list_run_name+=("as-mlpmixer-ex-5")
list_model_params+=(
  '{
    "backbone": {
      "img_sizes": [240, 60, 30, 15],
      "patch_sizes": [4, 2, 2, 2],
      "act_layer": {
        "type": "GELU"
      },
      "hidden_c": 128,
      "num_layers": [3, 4, 6, 3],
      "list_dilations": [
        [1,1,1],
        [1,1,1,1],
        [1,1,1,1,1,1],
        [1,1,1]
      ]
    },
    "decode_head": {
      "act_cfg": {
        "type": "GELU"
      }
    }
  }')
  # +-------------------------------------Experiment #6---------------------------------------+
list_run_name+=("as-mlpmixer-ex-6")
list_model_params+=('{
  "backbone": {
    "img_sizes": [240, 60, 30, 15],
    "patch_sizes": [4, 2, 2, 2],
    "act_layer": {
      "type": "TReLU",
      "r1": 1.0,
      "r2": 0.01
    },
    "hidden_c": 128,
    "num_layers": [3, 4, 6, 3],
    "list_dilations": [
      [1, 1, 2],
      [1, 1, 2, 2],
      [1, 1, 2, 2, 3, 3],
      [1, 1, 2]
    ]
  },
  "decode_head": {
    "act_cfg": {
      "type": "TReLU",
      "r1": 1.0,
      "r2": 0.01
    }
  }
}')
# +-------------------------------------Experiment #7---------------------------------------+
list_run_name+=("as-mlpmixer-ex-7")
list_model_params+=(
  '{
    "backbone": {
      "img_sizes": [240, 60, 30, 15],
      "patch_sizes": [4, 2, 2, 2],
      "act_layer": {
        "type": "GELU"
      },
      "hidden_c": 128,
      "num_layers": [3, 4, 6, 3],
      "list_dilations": [
        [1, 1, 2],
        [1, 1, 2, 2],
        [1, 1, 2, 2, 3, 3],
        [1, 1, 2]
      ]
    },
    "decode_head": {
      "act_cfg": {
        "type": "GELU"
      }
    }
  }')
    # +-------------------------------------Experiment #8---------------------------------------+
list_run_name+=("as-mlpmixer-ex-8")
list_model_params+=('{
  "backbone": {
    "img_sizes": [240, 60, 30, 15],
    "patch_sizes": [4, 2, 2, 2],
    "act_layer": {
      "type": "TReLU",
      "r1": 1.0,
      "r2": 0.01
    },
    "hidden_c": 128,
    "num_layers": [3, 4, 6, 3],
    "list_dilations": [
      [1, 2, 3],
      [1, 2, 3, 4],
      [1, 2, 3, 4, 5, 6],
      [1, 2, 3]
    ]
  },
  "decode_head": {
    "act_cfg": {
      "type": "TReLU",
      "r1": 1.0,
      "r2": 0.01
    }
  }
}')
# +-------------------------------------Experiment #9---------------------------------------+
list_run_name+=("as-mlpmixer-ex-9")
list_model_params+=(
  '{
    "backbone": {
      "img_sizes": [240, 60, 30, 15],
      "patch_sizes": [4, 2, 2, 2],
      "act_layer": {
        "type": "GELU"
      },
      "hidden_c": 128,
      "num_layers": [3, 4, 6, 3],
      "list_dilations": [
        [1, 2, 3],
        [1, 2, 3, 4],
        [1, 2, 3, 4, 5, 6],
        [1, 2, 3]
      ]
    },
    "decode_head": {
      "act_cfg": {
        "type": "GELU"
      }
    }
  }')
# +-------------------------------------Experiment #10---------------------------------------+
list_run_name+=("as-mlpmixer-ex-10")
list_model_params+=('{
  "backbone": {
    "img_sizes": [240, 60, 30, 15],
    "patch_sizes": [4, 2, 2, 2],
    "act_layer": {
      "type": "TReLU",
      "r1": 1.0,
      "r2": 0.01
    },
    "hidden_c": 128,
    "num_layers": [3, 4, 6, 3],
    "list_dilations": [
      [1, 1, 2, 2, 3, 3],
      [1, 1, 2, 2, 3, 3],
      [1, 1, 2, 2, 3, 3],
      [1, 1, 2, 2, 3, 3],
    ]
  },
  "decode_head": {
    "act_cfg": {
      "type": "TReLU",
      "r1": 1.0,
      "r2": 0.01
    }
  }
}')
# +-------------------------------------Experiment #11---------------------------------------+
list_run_name+=("as-mlpmixer-ex-11")
list_model_params+=(
  '{
    "backbone": {
      "img_sizes": [240, 60, 30, 15],
      "patch_sizes": [4, 2, 2, 2],
      "act_layer": {
        "type": "GELU"
      },
      "hidden_c": 128,
      "num_layers": [3, 4, 6, 3],
      "list_dilations": [
        [1, 1, 2, 2, 3, 3],
        [1, 1, 2, 2, 3, 3],
        [1, 1, 2, 2, 3, 3],
        [1, 1, 2, 2, 3, 3],
      ]
    },
    "decode_head": {
      "act_cfg": {
        "type": "GELU"
      }
    }
  }')
# +-----------------------------------------------------------------------------------------+
# +-------------------------------------Run code--------------------------------------------+
# +-----------------------------------------------------------------------------------------+
length=${#list_run_name[@]}
for ((i=0; i<$length; i++)); do
    run_name=${list_run_name[$i]}
    model_params=${list_model_params[$i]}
    uv run python train.py \
      --epochs=$epochs \
      --batch=$batch \
      --config_name=$config_name \
      --decay=$decay \
      --lr_scheduler="$lr_scheduler" \
      --run_name="$run_name" \
      --model_params="$model_params" \
      --combined_loss="$combined_loss" \
      --combined_loss_weights="$combined_loss_weights"
done
