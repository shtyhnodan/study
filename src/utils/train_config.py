"""Training configuration module.

Provides dataclass-based configuration for the MADOS trainer.
"""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

# Default loss weights for CrossEntropyLoss
# Original MariNext authors' weights for 16-class segmentation
COMBINED_LOSS_WEIGHTS: List[float] = [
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


@dataclass
class TrainerConfig:
    """Configuration for the trainer.

    Contains all options that are defined in train.py and used in _train.py.
    """

    # Data paths
    path: str = "./data/MADOS/numpy"  # Path of the images
    use_background: bool = False
    lazy_load: bool = False

    # Training mode
    mode: str = "train"  # select between train or test
    epochs: int = 20  # Number of epochs to run
    batch: int = 6  # Batch size
    resume_from_epoch: int = 0  # load model from previous epoch

    # Input parameters
    input_channels: int = 11  # Number of input bands
    weight_param: float = 1.03  # Weighting parameter for Loss Function

    # Augmentation settings
    vscp: bool = True
    use_hnm: bool = False
    hnm_confidence: float = 0.8
    hnm_multiplier: float = 1.0
    use_rnm: bool = False
    rnm_multiplier: float = 1.0
    replace_ratio: float = 0.5  # Ratio for vscp replacement in collate_fn

    # Loss function settings
    combined_loss: str = (
        '{"type": "CrossEntropyLoss", "reduction": "mean", "weight": {"type": "Tensor", "value": '
        + str(COMBINED_LOSS_WEIGHTS)
        + "} }"
    )
    combined_loss_weights: Optional[str] = None  # Set weights of every loss in Combined Loss (total sum == 1.0)
    label_smoothing: float = 0.0
    clip_grad: Optional[float] = None  # Gradient Cliping

    # Learning rate settings
    lr: float = 1e-3  # learning rate
    decay: float = 0  # learning rate decay
    lr_scheduler: str = '{"type": "ReduceLROnPlateau", "mode": "min", "factor": 0.7, "patience": 10}'

    # Checkpointing settings
    checkpoint_path: str = "./trained_models"  # folder to save checkpoints into (empty = this folder)

    # DataLoader settings
    num_workers: int = 0  # How many cpus for loading data (0 is the main process)
    pin_memory: bool = False  # Use pinned memory or not
    prefetch_factor: Optional[int] = None  # Number of sample loaded in advance by each worker
    persistent_workers: bool = False  # This allows to maintain the workers Dataset instances alive.

    # MLflow settings
    config_name: str = "original"  # Config name
    experiment_name: str = "Default"  # Experiment name
    run_name: str = "marinext"  # Experiment name

    # Model compilation and multiprocessing
    compile_mode: Optional[str] = None  # Compile model or not
    multiprocessing_context: Optional[str] = None

    # Model parameters (JSON string)
    model_params: Optional[str] = None

    # Reproducibility
    seed: int = 7


def config_from_dict(options: Dict[str, Any]) -> TrainerConfig:
    """Convert a dictionary of options to TrainerConfig.

    Args:
        options: Dictionary with option names and values from argparse

    Returns:
        TrainerConfig instance with populated fields
    """
    return TrainerConfig(**options)


def config_to_dict(config: TrainerConfig) -> Dict[str, Any]:
    """Convert TrainerConfig to a dictionary.

    Args:
        config: TrainerConfig instance

    Returns:
        Dictionary representation of the config
    """
    return asdict(config)
