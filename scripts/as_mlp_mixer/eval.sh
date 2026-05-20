#!/usr/bin/env sh
config_name="as-mlpmixer-hamhead"
model_path="/data/Development/My/my_mados/mlruns/0/b535e1404a414ecfb2f6eb08ddc86328/artifacts/models/model-best-oa.pth"
predict_masks=False
skip_eval=False
model_post_process_mode="original"
attach_to_process=False
model_params='{
  "backbone": {
    "list_dilations": [[1, 1, 2], [1, 1, 2], [1, 1, 2, 2, 3], [1, 1]],
    "act_layer": {
      "type": "TReLU",
      "r1": 1.0,
      "r2": 0.01
    },
    "norm_cfg": {
      "type": "AdaptiveBatchNorm"
    }
  },
  "decode_head": {
    "act_cfg": {
      "type": "TReLU",
      "r1": 1.0,
      "r2": 0.01
    },
    "norm_cfg": {
      "type": "AdaptiveBatchNorm"
    },
    "num_classes": 15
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
