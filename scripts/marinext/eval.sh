#!/usr/bin/env sh
config_name="original"
model_path="/data/Development/My/my_mados/mlruns/0/c7b17601acbd4e5a936f0553469cbed7/artifacts/models/model-best-oa.pth"
predict_masks=False
skip_eval=False
model_post_process_mode="original"
attach_to_process=False
model_params='{
  "backbone": {
    "act_layer": {
      "type": "GELU"
    }
  },
  "decode_head": {
    "act_cfg": {
      "type": "ReLU",
      "inplace": true
    }
  }
}'
mode="test"

uv run python -m src.eval \
  --config_name="$config_name" \
  --model_path=$model_path \
  --model_params="$model_params" \
  --mode=$mode \
  --predict_masks=$predict_masks \
  --skip_eval=$skip_eval \
  --model_post_process_mode=$model_post_process_mode \
  --attach_to_process=$attach_to_process
