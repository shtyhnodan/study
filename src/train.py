import argparse
import json
import logging
from pathlib import Path

from src import ROOT_DIR
from src._train import main
from src.utils.assets import bool_flag
from src.utils.train_config import config_from_dict, config_to_dict

if __name__ == "__main__":

    # Constants
    COMBINED_LOSS_WEIGHTS = [
        0.146235866854831,
        1.1296907635895326,
        1.1238355801925843,
        1.1262457770109087,
        1.1277254540551156,
        1.1235860406657585,
        1.0162602905122162,
        1.0651416186429759,
        0.6078950421426759,
        1.128779384485721,
        1.0127805851912581,
        0.9757113535713473,
        1.1128645209809702,
        1.1228895270783867,
        1.0913469379760719,
        1.0890112570496477,
    ]

    parser = argparse.ArgumentParser()

    # Options
    parser.add_argument("--path", default=str(Path(ROOT_DIR) / "data" / "MADOS" / "numpy"), help="Path of the images")
    parser.add_argument("--lazy_load", default=False, type=bool_flag, help="Lazy load dataset data")
    parser.add_argument("--use_background", type=bool_flag, default=True)
    parser.add_argument("--mode", default="train", help="select between train or test")
    parser.add_argument("--epochs", default=20, type=int, help="Number of epochs to run")
    parser.add_argument("--batch", default=6, type=int, help="Batch size")
    parser.add_argument("--resume_from_epoch", default=0, type=int, help="load model from previous epoch")
    parser.add_argument("--input_channels", default=11, type=int, help="Number of input bands")
    parser.add_argument("--weight_param", default=1.03, type=float, help="Weighting parameter for Loss Function")

    # Augmentation
    parser.add_argument("--use_hnm", type=bool_flag, default=True)
    parser.add_argument("--hnm_confidence", type=float, default=0.8, help="NMS confidence threshold")
    parser.add_argument(
        "--hnm_multiplier", type=float, default=1.0, help="NMS multiplier for calculating nms pixels as % of fg pixels"
    )
    parser.add_argument("--use_rnm", type=bool_flag, default=True)
    parser.add_argument(
        "--rnm_multiplier", type=float, default=1.0, help="RMS multiplier for calculating rms pixels as % of fg pixels"
    )
    parser.add_argument("--vscp", type=bool_flag, default=True)
    parser.add_argument(
        "--replace_ratio",
        type=float,
        default=0.5,
        help="Ratio for vscp replacement in collate_fn",
    )

    # Optimization
    parser.add_argument(
        "--combined_loss",
        default='{"type": "CrossEntropyLoss", "reduction": "none", "weight": {"type": "Tensor", "value": '
        + str(COMBINED_LOSS_WEIGHTS)
        + "} }",
        type=str,
        help="Build Combined Loss",
    )
    parser.add_argument(
        "--combined_loss_weights",
        default=None,
        type=str,
        help="Set weights of every loss in Combined Loss (total sum == 1.0)",
    )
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
        default=None,
        help="folder to save checkpoints into (empty = this folder)",
    )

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
    parser.add_argument("--config_name", default="original", type=str, help="Config name")
    parser.add_argument("--experiment_name", default="Default", type=str, help="Experiment name")
    parser.add_argument("--run_name", default="marinext", type=str, help="Experiment name")
    parser.add_argument("--compile_mode", default=None, type=str, help="Compile model or not")
    parser.add_argument("--multiprocessing_context", default=None, type=str)
    parser.add_argument("--model_params", default=None, type=str)
    parser.add_argument("--seed", default=7, type=int, help="Random seed for reproducibility")

    args = parser.parse_args()

    # Convert argparse args to TrainerConfig
    config = config_from_dict(vars(args))

    logging.info("parsed input parameters:")
    logging.info(json.dumps(config_to_dict(config), indent=2))

    main(config)
