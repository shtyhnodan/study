import argparse
import ast
import json
import logging
import os
from os.path import dirname as up

from _train import main
from utils.assets import bool_flag

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    # Options
    parser.add_argument("--path", default="./data/MADOS/numpy", help="Path of the images")

    parser.add_argument("--mode", default="train", help="select between train or test ")
    parser.add_argument("--epochs", default=120, type=int, help="Number of epochs to run")
    parser.add_argument("--batch", default=16, type=int, help="Batch size")
    parser.add_argument("--resume_from_epoch", default=0, type=int, help="load model from previous epoch")

    parser.add_argument("--input_channels", default=11, type=int, help="Number of input bands")
    parser.add_argument("--output_channels", default=15, type=int, help="Number of output classes")
    parser.add_argument("--weight_param", default=1.03, type=float, help="Weighting parameter for Loss Function")

    # Optimization
    parser.add_argument("--vscp", type=bool_flag, default=True)
    parser.add_argument("--label_smoothing", default=0.0, type=float, help="Label smoothing")
    parser.add_argument("--clip_grad", default=None, type=float, help="Gradient Cliping")
    parser.add_argument("--lr", default=5e-4, type=float, help="learning rate")
    parser.add_argument("--decay", default=1e-2, type=float, help="learning rate decay")
    parser.add_argument(
        "--reduce_lr_on_plateau", default=1, type=int, help="reduce learning rate when no increase (0 or 1)"
    )
    parser.add_argument("--factor", default=0.7, type=float, help="reduce learning rate factor for lr")
    parser.add_argument("--patience", default=5, type=int, help="reduce learning rate patience from 1 to epoch_count")
    parser.add_argument(
        "--lr_steps", default="[30,50,70]", type=str, help="Specify the steps that the lr will be reduced"
    )

    # Evaluation/Checkpointing
    parser.add_argument(
        "--checkpoint_path",
        default=os.path.join(up(os.path.abspath(__file__)), "trained_models"),
        help="folder to save checkpoints into (empty = this folder)",
    )
    parser.add_argument("--eval_every", default=1, type=int, help="How frequently to run evaluation (epochs)")

    # EMA related parameters
    parser.add_argument("--model_ema", type=bool_flag, default=False)
    parser.add_argument("--model_ema_decay", type=float, default=0.999, help="")
    parser.add_argument("--model_ema_eval", type=bool_flag, default=True, help="Using ema to eval during training.")

    # misc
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
    parser.add_argument("--multiprocessing_context", default=None, type=str)
    # parser.add_argument("--multiprocessing_context", default="spawn", type=str)
    parser.add_argument("--tensorboard", default="tsboard_segm", type=str, help="Name for tensorboard run")

    parser.add_argument("--config_name", default="original", type=str, help="Config name")
    parser.add_argument("--experiment_name", default="Default", type=str, help="Experiment name")

    args = parser.parse_args()
    options = vars(args)  # convert to ordinary dict

    # lr_steps list or single float
    lr_steps = ast.literal_eval(options["lr_steps"])
    if type(lr_steps) is list:
        pass
    elif type(lr_steps) is int:
        lr_steps = [lr_steps]
    else:
        raise ValueError("lr_steps must be list or number")

    options["lr_steps"] = lr_steps

    logging.info("parsed input parameters:")
    logging.info(json.dumps(options, indent=2))

    main(options, args)
