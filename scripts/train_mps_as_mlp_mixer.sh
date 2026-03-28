#!/usr/bin/env sh
# Base vars
epochs=20
batch=8
config_name="as-mlpmixer-hamhead-with-trelu"
decay=1e-2
lr_scheduler='{"type": "CosineAnnealingLR", "T_max": 20, "eta_min": 1e-6, "last_epoch": -1}'

# For TReLU
#list_model_params+=('{"backbone": {"act_layer": {"type": "TReLU", "r1": 1.0, "r2": 0.01}}, "decode_head": {"act_cfg": {"type": "TReLU", "r1": 1.0, "r2": 0.01}}}')

# Experiment info
list_run_name=()
list_model_params=()

list_run_name+=("as-mlpmixer-gelu (3-4-6-3)-128")
list_model_params+=('{"backbone": {"act_layer": {"type": "GELU"}, "hidden_c": 128, "num_layers": [3, 4, 6, 3], "list_dilations": [[1,1,1], [1,1,1,1], [1,1,1,1,1,1], [1,1,1]]}, "decode_head": {"act_cfg": {"type": "GELU"}}}')

list_run_name+=("as-mlpmixer-gelu (3-4-6-3)-128-x2d")
list_model_params+=('{"backbone": {"act_layer": {"type": "GELU"}, "hidden_c": 128, "num_layers": [3, 4, 6, 3], "list_dilations": [[1,1,2], [1,1,2,2], [1,1,2,2,3,3], [1,1,2]]}, "decode_head": {"act_cfg": {"type": "GELU"}}}')


length=${#list_run_name[@]}
for ((i=0; i<$length; i++)); do
    run_name=${list_run_name[$i]}
    model_params=${list_model_params[$i]}
    uv run python train_mps.py \
      --epochs=$epochs \
      --batch=$batch \
      --config_name=$config_name \
      --decay=$decay \
      --lr_scheduler="$lr_scheduler" \
      --run_name="$run_name" \
      --model_params="$model_params"
done
