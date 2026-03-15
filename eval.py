import argparse
import os

from _eval import main, root_path
from utils.assets import bool_flag

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--path", default="./data/MADOS/numpy", help="Path of the images")
    parser.add_argument("--split", default="test", type=str, help="Which dataset split (test or val)")
    parser.add_argument(
        "--test_time_augmentations",
        default=True,
        type=bool_flag,
        help="Generate maps and score based on multiple augmented testing samples? (Use batch = 1 !!!) ",
    )

    parser.add_argument("--batch", default=1, type=int, help="Number of epochs to run")

    # Unet parameters
    parser.add_argument("--input_channels", default=11, type=int, help="Number of input bands")
    parser.add_argument("--output_channels", default=15, type=int, help="Number of output classes")

    # Unet model path
    parser.add_argument(
        "--model_path",
        default="/data/Development/My/my_mados/mlruns/0/5230519aa6ef4520ba1130031e0c1f62/artifacts/models/model-best-oa.pth",
        help="Path to pytorch model",
    )
    parser.add_argument(
        "--results_percentage", default=True, type=bool_flag, help="Generate confusion matrix results in percentage?"
    )

    # Produce Predicted Masks
    parser.add_argument("--predict_masks", default=False, type=bool_flag, help="Generate test set prediction masks?")
    parser.add_argument(
        "--gen_masks_path",
        default=os.path.join(root_path, "data", "predicted_marinext"),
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

    parser.add_argument("--config_name", default="original", type=str, help="Config name")
    parser.add_argument("--compile_mode", default=None, type=str, help="Compile model or not")
    parser.add_argument("--multiprocessing_context", default=None, type=str)
    parser.add_argument("--model_params", default=None, type=str)

    args = parser.parse_args()
    options = vars(args)  # convert to ordinary dict

    main(options)
