#!/usr/bin/env sh
config_name="as-mlpmixer-hamhead-with-trelu"
model_path="/data/Development/My/my_mados/mlruns/0/0b0f595ea78d46098b4680d3b7659d9f/artifacts/models/model.pth"
model_params='{"backbone": {"act_layer": {"type": "TReLU", "r1": 1.0, "r2": 0.01}, "hidden_c": 128, "num_layers": [3, 4, 6, 3], "list_dilations": [[1,1,1], [1,1,1,1], [1,1,1,1,1,1], [1,1,1]]}}'
split="test"

uv run python eval.py \
  --config_name="$config_name" \
  --model_path=$model_path \
  --model_params="$model_params" \
  --split=$split
