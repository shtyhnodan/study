#!/usr/bin/env sh
config_name="vit-mlpmixer-hamhead"
model_path="./mlruns/0/f7d18ef253c44bea813919aa812d4bda/artifacts/models/model-best-oa.pth"
predict_masks=False
skip_eval=False
model_post_process_mode="full"
background_idx=-1
attach_to_process=False
model_params='{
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
  --attach_to_process=$attach_to_process \
  --background_idx=$background_idx
