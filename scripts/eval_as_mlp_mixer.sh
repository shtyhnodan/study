#!/usr/bin/env sh
config_name="as-mlpmixer-hamhead"
model_path="/data/Development/My/my_mados/mlruns/0/1697626f422d454f808480fe9aa5a81c/artifacts/models/model-best-oa.pth"
model_params='{
  "backbone": {
    "img_sizes": [240, 60, 30, 15],
    "patch_sizes": [4, 2, 2, 2],
    "act_layer": {
      "type": "TReLU",
      "r1": 1.0,
      "r2": 0.01
    },
    "mlp_ratios": [8, 8, 4, 4],
    "num_layers": [3, 3, 5, 2],
    "list_dilations": [
      [1, 1, 1],
      [1, 1, 1],
      [1, 1, 1, 1, 1],
      [1, 1]
    ]
  },
  "decode_head": {
    "act_cfg": {
      "type": "TReLU",
      "r1": 1.0,
      "r2": 0.01
    }
  }
}'
split="test"

uv run python eval.py \
  --config_name="$config_name" \
  --model_path=$model_path \
  --model_params="$model_params" \
  --split=$split
