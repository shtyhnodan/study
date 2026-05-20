import json
import logging
import os
import random
import tempfile
from dataclasses import asdict, fields
from functools import partial
from pathlib import Path
from time import time
from typing import Any, Optional

import mlflow
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src import ROOT_DIR
from src.dataset import MADOSNumpy as MADOS
from src.dataset.utils import HardNegativeMining, RandomNegativeMining, vscp_torch
from src.models import EncoderDecoder
from src.models.configs import ModelConfigFabric
from src.models.custom.loss import build_combined_loss
from src.utils.metrics import Metrics, evaluation
from src.utils.mlflow_arifact_path_replacer import MLflowArifactPathReplacer
from src.utils.model_params import mlflow_log_model_params, update_model_cfg
from src.utils.seed_manager import SeedManager
from src.utils.train_config import TrainerConfig

mlflow.set_tracking_uri(Path(__file__).parent.parent / "mlruns")
logging.info(f"MLflow set tracking uri: {mlflow.get_tracking_uri()}")

timestamp = time()
logging.basicConfig(
    filename=os.path.join(ROOT_DIR, "logs", f"log_marinext_{timestamp}.log"),
    filemode="a",
    level=logging.INFO,
    format="%(name)s - %(levelname)s - %(message)s",
)
logging.info("*" * 10)


def vscp_collate_fn(batch: list, background: int = -1, replace_ratio: float = 0.5) -> Any:
    """Collate function for VSCP dataset.

    Args:
        batch: List of tuples containing (image, target) pairs from the dataset
        background: Background class index (-1 if not using background)
        replace_ratio: Ratio of background pixels to replace during augmentation

    Returns:
        Processed batch tensor with VSCP transformations applied.
    """
    image = np.stack([b[0] for b in batch])
    target = np.stack([b[1] for b in batch])
    return vscp_torch(image=image, target=target, background=background, replace_ratio=replace_ratio)


def hnm_rms_postprocess(
    targets: torch.Tensor,
    logits: torch.Tensor,
    background: int = 0,
    hnm: HardNegativeMining = None,
    rms: RandomNegativeMining = None,
) -> Optional[torch.Tensor]:
    combo_mask = None
    if hnm:
        hnm_mask = hnm(logits=logits, targets=targets)
        fg_mask = targets != background
        combo_mask = hnm_mask
    else:
        hnm_mask, fg_mask = None, None
    if rms:
        rms_mask = rms(targets=targets, fg_mask=fg_mask, fg_plus_mask=hnm_mask)
        combo_mask = combo_mask | rms_mask if combo_mask is not None else rms_mask
    return combo_mask | fg_mask if combo_mask is not None else None


def parse_none(obj):
    for key, value in obj.items():
        if value == "None":
            obj[key] = None
    return obj


###############################################################
# Training                                                    #
###############################################################
def main(config: TrainerConfig) -> None:
    """Main training function for MADOS model.

    Executes the complete training pipeline including reproducibility setup,
    data loading, model initialization, optimization with mixed precision
    support, and evaluation tracking via MLflow.

    Args:
        config: TrainerConfig containing all training parameters including
                model configuration, data paths, batch size, epochs, and
                optimization settings.
    """
    # Replacing artifact path's in meta.yaml for all experiments if needed
    mlflow_artifact_path_replacer = MLflowArifactPathReplacer()
    mlflow_artifact_path_replacer.run()
    # Reproducibility
    # Limit the number of sources of nondeterministic behavior
    seed_manager = SeedManager(seed=config.seed, deterministic=False)
    seed_manager.set_all_seeds()
    logging.info(f"Reproducibility: seed={seed_manager.seed}, deterministic={seed_manager.deterministic}")
    logging.info(
        f"cuDNN deterministic: {torch.backends.cudnn.deterministic}, benchmark: {torch.backends.cudnn.benchmark}"
    )

    def seed_worker(worker_id):
        # DataLoader Workers Reproducibility
        worker_seed = worker_id + seed_manager.seed
        np.random.seed(worker_seed)
        random.seed(worker_seed)

    g = torch.Generator()
    g.manual_seed(seed_manager.seed)

    # Use gpu or cpu
    if torch.cuda.is_available():
        device, device_type = torch.device("cuda"), "cuda"
    elif torch.mps.is_available():
        device, device_type = torch.device("mps"), "mps"
    else:
        device, device_type = torch.device("cpu"), "cpu"

    config_name = config.config_name
    cfg = ModelConfigFabric.create(name=config_name)

    # Update cfg by config
    if config.model_params:
        new_model_params = json.loads(config.model_params, object_hook=parse_none)
        cfg = update_model_cfg(cfg=cfg, new_info=new_model_params)

    # Log params by config
    mlflow_log_model_params(model_params=cfg)

    model = EncoderDecoder(cfg=cfg)
    model.to(device)

    if torch.__version__.startswith("2.") and device_type != "mps":
        model = torch.compile(model, mode="reduce-overhead")  # или mode="max-autotune"

    # Load model from specific epoch to continue the training or start the evaluation
    if config.resume_from_epoch >= 1:
        resume_model_dir = os.path.join(config.checkpoint_path, str(config.resume_from_epoch))
        model_file = os.path.join(resume_model_dir, "model.pth")
        logging.info("Loading model files from folder: %s", model_file)
        if not os.path.exists(model_file):
            raise FileNotFoundError(f"Checkpoint file not found: {model_file}")

        checkpoint = torch.load(model_file, map_location=device)
        model.load_state_dict(checkpoint)

        del checkpoint  # dereference
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if torch.mps.is_available():
            torch.mps.empty_cache()

    weights = config.combined_loss_weights
    weights = json.loads(weights) if weights else None
    criterion = build_combined_loss(
        losses_cfg=json.loads(config.combined_loss, object_hook=parse_none), weights=weights, device=device
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.decay)

    # scaler = torch.amp.GradScaler("cuda" if torch.cuda.is_available() else "cpu")
    # TODO: Enable mixed precision training by setting scaler to the line above
    scaler = None

    # Learning Rate scheduler
    scheduler_info = json.loads(config.lr_scheduler)
    scheduler_type = scheduler_info.pop("type")
    scheduler = getattr(torch.optim.lr_scheduler, scheduler_type)
    scheduler = scheduler(optimizer, **scheduler_info)

    # Construct Data loader
    background = 0 if config.use_background else -1
    dataset_train = MADOS(config.path, mode="train", use_background=config.use_background, lazy=config.lazy_load)
    dataset_val = MADOS(config.path, mode="test", use_background=config.use_background, lazy=config.lazy_load)
    train_loader = DataLoader(
        dataset_train,
        batch_size=config.batch,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        prefetch_factor=config.prefetch_factor,
        persistent_workers=config.persistent_workers,
        worker_init_fn=seed_worker,
        generator=g,
        drop_last=False,
        multiprocessing_context=config.multiprocessing_context,
        collate_fn=(
            partial(vscp_collate_fn, background=background, replace_ratio=config.replace_ratio) if config.vscp else None
        ),
    )

    val_loader = DataLoader(
        dataset_val,
        batch_size=config.batch,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        prefetch_factor=config.prefetch_factor,
        persistent_workers=config.persistent_workers,
        worker_init_fn=seed_worker,
        generator=g,
        multiprocessing_context=config.multiprocessing_context,
    )

    # Start training
    start = config.resume_from_epoch + 1
    epochs = config.epochs

    # Add params to mlflow
    if mlflow.get_experiment_by_name(config.experiment_name) is None:
        mlflow.create_experiment(config.experiment_name)
    mlflow.log_params(asdict(config))

    best_sub_acc_epoch = 0
    best_metrics = {key: 0.0 for key in [getattr(Metrics, field.name) for field in fields(Metrics)]}

    mlflow.set_tag("mlflow.runName", config.run_name)

    # Model post-processing
    hnm = HardNegativeMining(confidence=config.hnm_confidence, background=background) if config.use_background else None
    rms = RandomNegativeMining(rms_multiplier=config.rnm_multiplier, background=background) if config.use_rnm else None

    if config.mode == "train":
        ###############################################################
        # Start Training                                              #
        ###############################################################
        for epoch in range(start, epochs + 1):
            model.train()
            training_loss = {"total": 0}
            training_batches = 0

            for images, targets in tqdm(train_loader, desc="training"):
                images = images.to(device, non_blocking=config.pin_memory)
                targets = targets.long().to(device, non_blocking=config.pin_memory)
                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast(device_type=device_type, enabled=scaler is not None):
                    logits = model(images)
                    # Postprocessing inputs for correct
                    combo_mask = hnm_rms_postprocess(logits=logits, targets=targets, hnm=hnm, rms=rms)
                    losses_info, total_loss = criterion(logits, targets)
                    # TODO always use mean-reduction
                    if config.use_hnm or config.use_rnm:
                        total_loss = total_loss[combo_mask].mean()
                        losses_info = {key: value[combo_mask].mean() for key, value in losses_info.items()}

                if not torch.isfinite(total_loss).item():
                    raise RuntimeError(
                        f"Nan/Inf loss detected at epoch {epoch}, batch skipped. "
                        f"Loss value: {total_loss.item()}. "
                        f"Image range: [{images.min().item():.4f}, {images.max().item():.4f}]"
                    )

                if scaler:
                    total_loss = total_loss.float()
                    scaler.scale(total_loss).backward()
                    scaler.unscale_(optimizer)
                    if config.clip_grad:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip_grad)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    total_loss.backward()
                    if config.clip_grad:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip_grad)
                    optimizer.step()

                current_batch_size = targets.shape[0]
                training_batches += current_batch_size

                training_loss["total"] += total_loss.item() * current_batch_size
                for loss_name, loss_value in losses_info.items():
                    if loss_name not in training_loss:
                        training_loss[loss_name] = 0
                    training_loss[loss_name] += loss_value.item() * current_batch_size

            for k, v in training_loss.items():
                training_loss[k] = v / training_batches

            logging.info(f"Training losses: {training_loss}")
            # Add train metrics to mlflow
            for loss_name, loss_value in training_loss.items():
                mlflow.log_metric(f"Train {loss_name.lower()}", value=loss_value, step=epoch)
            ###############################################################
            # Start Evaluation                                            #
            ###############################################################
            model.eval()
            val_losses = {"total": 0}
            val_batches = 0
            all_preds, all_targets = [], []

            with torch.no_grad():
                for images, targets in tqdm(val_loader, desc="validating"):
                    images = images.to(device, non_blocking=config.pin_memory)
                    targets = targets.to(device, non_blocking=config.pin_memory)

                    logits = model(images)
                    losses_info, total_loss = criterion(logits, targets)
                    if config.use_hnm:
                        total_loss = total_loss.mean()
                        losses_info = {key: value.mean() for key, value in losses_info.items()}

                    mask = targets != -1
                    logits_filtered = logits.permute(0, 2, 3, 1)[mask]
                    target_filtered = targets[mask]

                    all_preds.append(logits_filtered.argmax(dim=1).cpu())
                    all_targets.append(target_filtered.cpu())

                    current_batch_size = targets.shape[0]
                    val_batches += current_batch_size
                    val_losses["total"] += total_loss.item() * current_batch_size
                    for loss_name, loss_value in losses_info.items():
                        val_losses.setdefault(loss_name, 0)
                        val_losses[loss_name] += loss_value.item() * current_batch_size

                y_predicted_val = torch.cat(all_preds).numpy()
                y_true_val = torch.cat(all_targets).numpy()

                ####################################################################
                # Save Best Metrics & Artifact for Mlflow #
                ####################################################################
                acc_val = evaluation(y_predicted_val, y_true_val)
                if acc_val[Metrics.VAL_SUBSET_ACC] > best_metrics[Metrics.VAL_SUBSET_ACC]:
                    for key, value in acc_val.items():
                        best_metrics[key] = value
                    best_sub_acc_epoch = epoch
                    mlflow.log_metric("val_subset_acc_best_epoch", value=epoch, step=0)
                    logging.info(f"Save model with OA: {best_metrics[Metrics.VAL_SUBSET_ACC]:3f}")
                    with tempfile.TemporaryDirectory() as folder:
                        fixed_path = Path(folder) / "model-best-oa.pth"
                        torch.save(model.state_dict(), fixed_path)
                        mlflow.log_artifact(str(fixed_path), "models")
                elif epoch == config.epochs:
                    with tempfile.TemporaryDirectory() as folder:
                        fixed_path = Path(folder) / f"model-epoch-{epoch}.pth"
                        torch.save(model.state_dict(), fixed_path)
                        mlflow.log_artifact(str(fixed_path), "models")

            for k, v in val_losses.items():
                val_losses[k] = v / val_batches

            logging.info("\n")
            logging.info("Evaluating model..")
            logging.info(f"Val losses: {val_losses}")
            logging.info(f"RESULTS AFTER EPOCH {epoch}:")
            logging.info("Evaluation: " + str(acc_val))

            # Add val metrics to mlflow
            for loss_name, loss_value in val_losses.items():
                mlflow.log_metric(f"Val {loss_name.lower()}", value=loss_value, step=epoch)
            mlflow.log_metric("lr", value=scheduler.get_last_lr()[0], step=epoch)
            mlflow.log_metrics(acc_val, step=epoch)
            mlflow.log_metric("val_subset_acc_best_epoch", value=best_sub_acc_epoch, step=0)
            for key, value in best_metrics.items():
                mlflow.log_metric(f"{key}_best", value=value, step=0)
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_losses["total"])
            else:
                scheduler.step()
