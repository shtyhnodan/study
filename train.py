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
    parser.add_argument("--epochs", default=20, type=int, help="Number of epochs to run")
    parser.add_argument("--batch", default=6, type=int, help="Batch size")
    parser.add_argument("--resume_from_epoch", default=0, type=int, help="load model from previous epoch")

    parser.add_argument("--input_channels", default=11, type=int, help="Number of input bands")
    parser.add_argument("--output_channels", default=15, type=int, help="Number of output classes")
    parser.add_argument("--weight_param", default=1.03, type=float, help="Weighting parameter for Loss Function")

    # Optimization
    parser.add_argument(
        "--combined_loss",
        default='{"type": "CrossEntropyLoss", "reduction": "mean", "weight": {"type": "tensor", "value": [30.4733, 31.3520, 30.4733, 32.3243, 26.9870,  5.1454,  3.1206,  4.7128, 33.1559,  7.2959,  8.6952, 23.7037, 26.0265, 31.9836, 25.7302]}}',
        type=str,
        help="Build Combined Loss",
    )
    parser.add_argument(
        "--combined_loss_weights",
        default=None,
        type=str,
        help="Set weights of every loss in Combined Loss (total sum == 1.0)",
    )
    parser.add_argument("--vscp", type=bool_flag, default=True)
    parser.add_argument("--label_smoothing", default=0.0, type=float, help="Label smoothing")
    parser.add_argument("--clip_grad", default=None, type=float, help="Gradient Cliping")
    parser.add_argument("--lr", default=1e-3, type=float, help="learning rate")
    parser.add_argument("--decay", default=0, type=float, help="learning rate decay")
    parser.add_argument(
        "--lr_scheduler",
        default='{"type": "ReduceLROnPlateau", "mode": "min", "factor": 0.7, "patience": 10}',
        type=str,
    )

    # Evaluation/Checkpointing
    parser.add_argument(
        "--checkpoint_path",
        default=os.path.join(up(os.path.abspath(__file__)), "trained_models"),
        help="folder to save checkpoints into (empty = this folder)",
    )
    parser.add_argument("--eval_every", default=1, type=int, help="How frequently to run evaluation (epochs)")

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
    parser.add_argument("--tensorboard", default="tsboard_segm", type=str, help="Name for tensorboard run")

    parser.add_argument("--config_name", default="original", type=str, help="Config name")
    parser.add_argument("--experiment_name", default="Default", type=str, help="Experiment name")
    parser.add_argument("--run_name", default="marinext", type=str, help="Experiment name")
    parser.add_argument("--compile_mode", default=None, type=str, help="Compile model or not")
    parser.add_argument("--multiprocessing_context", default=None, type=str)
    parser.add_argument("--model_params", default=None, type=str)

    args = parser.parse_args()
    options = vars(args)  # convert to ordinary dict

    logging.info("parsed input parameters:")
    logging.info(json.dumps(options, indent=2))

    main(options, args)
