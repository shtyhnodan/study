#!/usr/bin/env sh
# Base vars
epochs=120
batch=8
config_name="as-mlpmixer-hamhead-with-trelu"
decay=1e-2
lr_scheduler='{"type": "CosineAnnealingLR", "T_max": 120, "eta_min": 1e-6, "last_epoch": -1}'

# Experiment info
list_run_name=()
list_model_params=()

list_run_name+=("as-mlpmixer (8-8-8-8)-256")
list_model_params+=('{"backbone": {"hidden_c": 256, "num_layers": [8, 8, 8, 8], "list_dilations": [[1,1,1,1,1,1,1,1], [1,1,1,1,1,1,1,1], [1,1,1,1,1,1,1,1], [1,1,1,1,1,1,1,1]]}}')

list_run_name+=("as-mlpmixer (8-8-8-8)-128")
list_model_params+=('{"backbone": {"hidden_c": 128, "num_layers": [8, 8, 8, 8], "list_dilations": [[1,1,1,1,1,1,1,1], [1,1,1,1,1,1,1,1], [1,1,1,1,1,1,1,1], [1,1,1,1,1,1,1,1]]}}')

list_run_name+=("as-mlpmixer (6-6-6-6)-256")
list_model_params+=('{"backbone": {"hidden_c": 256, "num_layers": [6, 6, 6, 6], "list_dilations": [[1,1,1,1,1,1], [1,1,1,1,1,1], [1,1,1,1,1,1], [1,1,1,1,1,1]]}}')

list_run_name+=("as-mlpmixer (6-6-6-6)-128")
list_model_params+=('{"backbone": {"hidden_c": 128, "num_layers": [6, 6, 6, 6], "list_dilations": [[1,1,1,1,1,1], [1,1,1,1,1,1], [1,1,1,1,1,1], [1,1,1,1,1,1]]}}')

list_run_name+=("as-mlpmixer (3-4-6-3)-256")
list_model_params+=('{"backbone": {"hidden_c": 256, "num_layers": [3, 4, 6, 3], "list_dilations": [[1,1,1], [1,1,1,1], [1,1,1,1,1,1], [1,1,1]]}}')

list_run_name+=("as-mlpmixer (3-4-6-3)-128")
list_model_params+=('{"backbone": {"hidden_c": 128, "num_layers": [3, 4, 6, 3], "list_dilations": [[1,1,1], [1,1,1,1], [1,1,1,1,1,1], [1,1,1]]}}')

# New dilations
list_run_name+=("as-mlpmixer (8-8-8-8)-256-x2d)")
list_model_params+=('{"backbone": {"hidden_c": 256, "num_layers": [8, 8, 8, 8], "list_dilations": [[1,1,2,2,3,3,4,4], [1,1,2,2,3,3,4,4], [1,1,2,2,3,3,4,4], [1,1,2,2,3,3,4,4]]}}')

list_run_name+=("as-mlpmixer (8-8-8-8)-128-x2d")
list_model_params+=('{"backbone": {"hidden_c": 128, "num_layers": [8, 8, 8, 8], "list_dilations": [[1,1,2,2,3,3,4,4], [1,1,2,2,3,3,4,4], [1,1,2,2,3,3,4,4], [1,1,2,2,3,3,4,4]]}}')

list_run_name+=("as-mlpmixer (6-6-6-6)-256-x2d")
list_model_params+=('{"backbone": {"hidden_c": 256, "num_layers": [6, 6, 6, 6], "list_dilations": [[1,1,2,2,3,3], [1,1,2,2,3,3], [1,1,2,2,3,3], [1,1,2,2,3,3]]}}')

list_run_name+=("as-mlpmixer (6-6-6-6)-128-x2d")
list_model_params+=('{"backbone": {"hidden_c": 128, "num_layers": [6, 6, 6, 6], "list_dilations": [[1,1,2,2,3,3], [1,1,2,2,3,3], [1,1,2,2,3,3], [1,1,2,2,3,3]]}}')

list_run_name+=("as-mlpmixer (3-4-6-3)-256-x2d")
list_model_params+=('{"backbone": {"hidden_c": 256, "num_layers": [3, 4, 6, 3], "list_dilations": [[1,1,2], [1,1,2,2], [1,1,2,2,3,3], [1,1,2]]}}')

list_run_name+=("as-mlpmixer (3-4-6-3)-128-x2d")
list_model_params+=('{"backbone": {"hidden_c": 128, "num_layers": [3, 4, 6, 3], "list_dilations": [[1,1,2], [1,1,2,2], [1,1,2,2,3,3], [1,1,2]]}}')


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
      --model_params="$model_params"
done
