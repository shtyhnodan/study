import argparse
import os

from src import ROOT_DIR
from src._eval import main
from src.utils.assets import bool_flag

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--attach_to_process", default=False, type=bool_flag)
    parser.add_argument("--model_post_process_mode", default="original", type=str)
    parser.add_argument("--background_idx", default=-1, type=int)
    parser.add_argument("--skip_eval", default=True, type=bool_flag)
    parser.add_argument("--path", default="./data/MADOS/numpy", help="Path of the images")
    parser.add_argument("--lazy_load", default=False, type=bool_flag, help="Lazy load dataset data")
    parser.add_argument("--original_path", default="/data/datasets/MADOS", help="Path of the images")
    parser.add_argument("--use_negative_slope", type=bool_flag, default=False)
    parser.add_argument("--mode", default="test", help="select between train or test")
    parser.add_argument(
        "--test_time_augmentations",
        default=True,
        type=bool_flag,
        help="Generate maps and score based on multiple augmented testing samples? (Use batch = 1 !!!) ",
    )

    parser.add_argument("--batch", default=1, type=int, help="Number of epochs to run")

    # Model parameters
    parser.add_argument("--input_channels", default=11, type=int, help="Number of input bands")
    parser.add_argument("--output_channels", default=15, type=int, help="Number of output classes")

    # Model model path
    parser.add_argument(
        "--model_path",
        default="/data/Development/My/my_mados/mlruns/0/5230519aa6ef4520ba1130031e0c1f62/artifacts/models/model-best-oa.pth",
        help="Path to pytorch model",
    )
    parser.add_argument(
        "--results_percentage", default=True, type=bool_flag, help="Generate confusion matrix results in percentage?"
    )

    # Produce Predicted Masks
    parser.add_argument("--predict_masks", default=True, type=bool_flag, help="Generate test set prediction masks?")
    parser.add_argument(
        "--gen_masks_path",
        default=os.path.join(ROOT_DIR, "data", "predicted_marinext"),
        help="Path to where to produce store predictions",
    )

    parser.add_argument(
        "--num_workers", default=0, type=int, help="How many cpus for loading data (0 is the main process)"
    )
    parser.add_argument("--pin_memory", default=False, type=bool_flag, help="Use pinned memory or not")
    parser.add_argument(
        "--prefetch_factor", default=None, type=int, help="Number of sample loaded in advance by each worker"
    )
    parser.add_argument(
        "--persistent_workers",
        default=False,
        type=bool_flag,
        help="This allows to maintain the workers Dataset instances alive.",
    )

    parser.add_argument("--config_name", default="vit-mlpmixer-hamhead", type=str, help="Config name")
    parser.add_argument("--compile_mode", default=None, type=str, help="Compile model or not")
    parser.add_argument("--multiprocessing_context", default=None, type=str)
    parser.add_argument(
        "--model_params",
        default='{"backbone":{"num_heads":1,"use_attention_key":true,"use_attention_value":true,"use_attentions":[true,false,false,false],"act_layer":{"type":"GELU"}},"decode_head":{"act_cfg":{"type":"GELU"},"num_classes":15}}',
        type=str,
    )

    args = parser.parse_args()
    options = vars(args)  # convert to ordinary dict

    main(options)
