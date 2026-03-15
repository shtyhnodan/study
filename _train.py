import json
import logging
import os
import random
import tempfile
from dataclasses import fields
from os.path import dirname as up
from pathlib import Path
from time import time

import mlflow
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset.mados_numpy import MADOSNumpy as MADOS
from models.configs.fabric import ModelConfigFabric
from models.custom.loss import build_combined_loss
from models.encoder_decoder import EncoderDecoder
from models.registry import MODELS
from utils.metrics import Metrics, evaluation
from utils.model_params import mlflow_log_model_params, update_model_cfg
from utils.seed_manager import SeedManager
from utils.vscp import VSCP_torch

MODELS.discover(start_path=Path(__file__).parent / "models", package_name="models")
mlflow.set_tracking_uri("file:./mlruns")

root_path = up(os.path.abspath(__file__))
time_now = str(time())
logging.basicConfig(
    filename=os.path.join(root_path, "logs", "log_marinext_" + time_now + ".log"),
    filemode="a",
    level=logging.INFO,
    format="%(name)s - %(levelname)s - %(message)s",
)
logging.info("*" * 10)


###############################################################
# Training                                                    #
###############################################################
def main(options, args):
    # Reproducibility
    # Limit the number of sources of nondeterministic behavior

    seed_manager = SeedManager(seed=7, deterministic=True)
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
        device = torch.device("cuda")
    elif torch.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    config_name = options["config_name"]
    cfg = ModelConfigFabric.create(name=config_name)

    # Update cfg by options
    if options["model_params"]:
        new_model_params = json.loads(options["model_params"])
        cfg = update_model_cfg(cfg=cfg, new_info=new_model_params)

    # Log params by options
    mlflow_log_model_params(model_params=cfg)
    del options["model_params"]

    model = EncoderDecoder(cfg=cfg)
    model.to(device)

    # Load model from specific epoch to continue the training or start the evaluation
    if options["resume_from_epoch"] > 1:

        resume_model_dir = os.path.join(options["checkpoint_path"], str(options["resume_from_epoch"]))
        model_file = os.path.join(resume_model_dir, "model.pth")
        logging.info("Loading model files from folder: %s" % model_file)

        checkpoint = torch.load(model_file, map_location=device)
        model.load_state_dict(checkpoint)

        del checkpoint  # dereference
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if torch.mps.is_available():
            torch.mps.empty_cache()

    weights = options["combined_loss_weights"]
    weights = json.loads(weights) if weights else None
    criterion = build_combined_loss(losses_cfg=json.loads(options["combined_loss"]), weights=weights, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=options["lr"], weight_decay=options["decay"])

    # Learning Rate scheduler
    scheduler_info = json.loads(options["lr_scheduler"])
    scheduler_type = scheduler_info.pop("type")
    scheduler = getattr(torch.optim.lr_scheduler, scheduler_type)
    scheduler = scheduler(optimizer, **scheduler_info)

    splits_path = os.path.join(options["path"], "splits")

    # Construct Data loader
    dataset_train = MADOS(options["path"], splits_path, "train")
    dataset_val = MADOS(options["path"], splits_path, "test")

    train_loader = DataLoader(
        dataset_train,
        batch_size=options["batch"],
        shuffle=True,
        num_workers=options["num_workers"],
        pin_memory=options["pin_memory"],
        prefetch_factor=options["prefetch_factor"],
        persistent_workers=options["persistent_workers"],
        worker_init_fn=seed_worker,
        generator=g,
        drop_last=False,
        multiprocessing_context=options["multiprocessing_context"],
    )

    val_loader = DataLoader(
        dataset_val,
        batch_size=options["batch"],
        shuffle=False,
        num_workers=options["num_workers"],
        pin_memory=options["pin_memory"],
        prefetch_factor=options["prefetch_factor"],
        persistent_workers=options["persistent_workers"],
        worker_init_fn=seed_worker,
        generator=g,
        multiprocessing_context=options["multiprocessing_context"],
    )

    # Start training
    start = options["resume_from_epoch"] + 1
    epochs = options["epochs"]
    eval_every = options["eval_every"]

    # Add params to mlflow
    if mlflow.get_experiment_by_name(options["experiment_name"]) is None:
        mlflow.create_experiment(options["experiment_name"])
    mlflow.log_params(options)

    best_sub_acc_epoch = 0
    best_metrics = {key: 0.0 for key in [getattr(Metrics, field.name) for field in fields(Metrics)]}

    # Write model-graph to Tensorboard
    mlflow.set_tag("mlflow.runName", options["run_name"])
    if options["mode"] == "train":

        ###############################################################
        # Start Training                                              #
        ###############################################################
        model.train()
        for epoch in range(start, epochs + 1):
            training_loss = {"total": 0}
            training_batches = 0
            for image, target in tqdm(train_loader, desc="training"):
                image = image.to(device)
                target = target.long().to(device)
                seed_manager.set_all_seeds(log_seed_status=False)
                if options["vscp"]:
                    image_augmented, target_augmented = VSCP_torch(image=image, target=target)
                    image = torch.cat([image, image_augmented])
                    target = torch.cat([target, target_augmented])
                optimizer.zero_grad()
                logits = F.interpolate(input=model(image), size=image.size()[2:4], mode="bilinear")
                try:
                    losses, total_losses = criterion(logits, target)
                except RuntimeError:
                    torch.use_deterministic_algorithms(True, warn_only=True)
                    losses, total_losses = criterion(logits, target)
                    torch.use_deterministic_algorithms(True)

                total_losses.backward()
                optimizer.step()

                current_batch_size = target.shape[0]
                training_batches += current_batch_size

                training_loss["total"] += total_losses.item() * current_batch_size
                for loss_name, loss_value in losses.items():
                    if loss_name not in training_loss:
                        training_loss[loss_name] = 0
                    training_loss[loss_name] += loss_value.item() * current_batch_size

                if options["clip_grad"] is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), options["clip_grad"])

            for k, v in training_loss.items():
                training_loss[k] = v / training_batches

            logging.info(f"Training losses: {training_loss.items()}")
            # Add train metrics to mlflow
            for loss_name, loss_value in training_loss.items():
                mlflow.log_metric(f"Train {loss_name.lower()}", value=loss_value, step=epoch)
            ###############################################################
            # Start Evaluation                                            #
            ###############################################################
            if epoch % eval_every == 0 or epoch == 1:
                model.eval()
                val_losses = {"total": 0}
                val_batches = 0
                y_true_val = []
                y_predicted_val = []

                with torch.no_grad():
                    for image, target in tqdm(val_loader, desc="validating"):

                        image = image.to(device)
                        target = target.to(device)

                        seed_manager.set_all_seeds(log_seed_status=False)

                        logits = model(image)
                        logits = F.interpolate(input=logits, size=(target.shape[-2], target.shape[-1]), mode="bilinear")

                        try:
                            losses, total_losses = criterion(logits, target)
                        except RuntimeError:
                            torch.use_deterministic_algorithms(True, warn_only=True)
                            losses, total_losses = criterion(logits, target)
                            torch.use_deterministic_algorithms(True)

                        # Accuracy metrics only on annotated pixels
                        logits = torch.movedim(logits, (0, 1, 2, 3), (0, 3, 1, 2))
                        logits = logits.reshape((-1, options["output_channels"]))
                        target = target.reshape(-1)
                        mask = target != -1
                        logits = logits[mask]
                        target = target[mask]

                        probs = torch.nn.functional.softmax(logits, dim=1).cpu().numpy()
                        target = target.cpu().numpy()

                        current_batch_size = target.shape[0]
                        val_batches += current_batch_size
                        val_losses["total"] += total_losses.item() * current_batch_size
                        for loss_name, loss_value in losses.items():
                            if loss_name not in val_losses:
                                val_losses[loss_name] = 0
                            val_losses[loss_name] += loss_value.item() * current_batch_size
                        y_predicted_val += probs.argmax(1).tolist()
                        y_true_val += target.tolist()

                    y_predicted_val = np.asarray(y_predicted_val)
                    y_true_val = np.asarray(y_true_val)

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
                    elif epoch == options["epochs"]:
                        with tempfile.TemporaryDirectory() as folder:
                            fixed_path = Path(folder) / f"model-epoch-{epoch}.pth"
                            torch.save(model.state_dict(), fixed_path)
                            mlflow.log_artifact(str(fixed_path), "models")

                for k, v in val_losses.items():
                    val_losses[k] = v / val_batches

                logging.info("\n")
                logging.info("Evaluating model..")
                logging.info(f"Val losses: {val_losses}")
                logging.info("RESULTS AFTER EPOCH " + str(epoch) + ": \n")
                logging.info("Evaluation: " + str(acc_val))

                # Add val metrics to mlflow
                for loss_name, loss_value in val_losses.items():
                    mlflow.log_metric(f"Val {loss_name.lower()}", value=loss_value, step=epoch)
                mlflow.log_metric("lr", value=scheduler.get_last_lr()[0], step=epoch)
                mlflow.log_metrics(acc_val, step=epoch)
                mlflow.log_metric("val_subset_acc_best_epoch", value=best_sub_acc_epoch, step=0)
                for key, value in best_metrics.items():
                    mlflow.log_metric(f"{key}_best", value=value, step=0)
                if scheduler_type == torch.optim.lr_scheduler.ReduceLROnPlateau.__name__:
                    scheduler.step(val_losses["total"])
                else:
                    scheduler.step()
                model.train()
