import logging
import os
import random
from os.path import dirname as up
from pathlib import Path
from time import time

import mlflow
import numpy as np
import torch
from timm.utils import ModelEma
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset.mados_numpy import MADOSNumpy as MADOS
from dataset.mados_numpy import class_distr, gen_weights
from models.configs.fabric import ModelConfigFabric
from models.custom.loss import CombinedLoss, DiceLoss
from models.encoder_decoder import EncoderDecoder
from models.registry import MODELS
from utils.assets import cosine_scheduler
from utils.metrics import Evaluation
from utils.vscp import VSCP_torch
from utils.seed_manager import SeedManager
import json
from typing import Dict, Any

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
def update_model_cfg(cfg: Dict[str, Any], new_info: Dict[str, Any], is_copy: bool = True) -> Dict[str, Any]:
    cfg_ = cfg.copy() if is_copy else cfg
    for k, v in new_info.items():
        if isinstance(v, dict):
            cfg_[k] = update_model_cfg(cfg=cfg_[k], new_info=v, is_copy=False)
        else:
            cfg_[k] = v
    return cfg_


def main(options, args):
    # Reproducibility
    # Limit the number of sources of nondeterministic behavior

    seed_manager = SeedManager(seed=7, deterministic=True)
    seed_manager.set_all_seeds()
    logging.info(f"Reproducibility: seed={seed_manager.seed}, deterministic={seed_manager.deterministic}")
    logging.info(
        f"cuDNN deterministic: {torch.backends.cudnn.deterministic}, benchmark: {torch.backends.cudnn.benchmark}")

    def seed_worker(worker_id):
        # DataLoader Workers Reproducibility
        worker_seed = worker_id + seed_manager.seed
        np.random.seed(worker_seed)
        random.seed(worker_seed)

    g = torch.Generator()
    g.manual_seed(seed_manager.seed)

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

    # Use gpu or cpu
    if torch.cuda.is_available():
        device = torch.device("cuda")
        device_name = "cuda"
    elif torch.mps.is_available():
        device = torch.device("mps")
        device_name = "mps"
    else:
        device = torch.device("cpu")
        device_name = "cpu"

    config_name = options["config_name"]
    cfg = ModelConfigFabric.create(name=config_name)

    # Update cfg by options
    if options["model_params"]:
        new_model_params = json.loads(options["model_params"])
        cfg = update_model_cfg(cfg=cfg, new_info=new_model_params)

    # Log params by options
    mlflow.log_params(params=cfg)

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

    model_ema = None
    if options["model_ema"]:
        model_ema = ModelEma(model, decay=options["model_ema_decay"], device=device, resume="")

        ema_decay_schedule = cosine_scheduler(options["model_ema_decay"], 0.999, options["epochs"], len(train_loader))

        print("Using EMA with decay = %.8f" % args.model_ema_decay)

    # Weighted Cross Entropy Loss & adam optimizer
    weight = gen_weights(class_distr, c=options["weight_param"])
    criterion = torch.nn.CrossEntropyLoss(
        ignore_index=-1, reduction="mean", weight=weight.to(device), label_smoothing=options["label_smoothing"]
    )
    # criterion_dice = DiceLoss()
    # criterion = CombinedLoss([criterion_ce, criterion_dice], weights=[0.5, 0.5])

    optimizer = torch.optim.AdamW(model.parameters(), lr=options["lr"], weight_decay=options["decay"])

    # Learning Rate scheduler
    scheduler_info = json.loads(options["lr_scheduler"])
    scheduler_type = scheduler_info.pop("type")
    scheduler = getattr(torch.optim.lr_scheduler, scheduler_type)
    scheduler = scheduler(optimizer, **scheduler_info)

    # Start training
    start = options["resume_from_epoch"] + 1
    epochs = options["epochs"]
    eval_every = options["eval_every"]

    # Add params to mlflow
    # mlflow.set_tag("mlflow.runName", options["experiment_name"])
    if mlflow.get_experiment_by_name(options["experiment_name"]) is None:
        mlflow.create_experiment(options["experiment_name"])
    mlflow.log_params(options)

    best_sub_acc, best_sub_acc_epoch = 0.0, 0

    # Write model-graph to Tensorboard
    mlflow.set_tag("mlflow.runName", options["run_name"])
    if options["mode"] == "train":

        ###############################################################
        # Start Training                                              #
        ###############################################################
        model.train()
        for epoch in range(start, epochs + 1):

            training_loss = []
            training_batches = 0

            i_board = 0
            for it, (image, target) in enumerate(tqdm(train_loader, desc="training")):

                it = len(train_loader) * (epoch - 1) + it  # global training iteration

                # For new torch-version
                image = image.to(device)
                target = target.long().to(device)

                if options["vscp"]:
                    # Old numpy-version
                    # image_augmented, target_augmented = VSCP(image.cpu().numpy(), target.cpu().numpy())
                    # image = torch.cat([image, torch.tensor(image_augmented).to(image.device)])
                    # target = torch.cat([target, torch.tensor(target_augmented).to(target.device)])

                    # New torch-version
                    image_augmented, target_augmented = VSCP_torch(image=image, target=target)
                    image = torch.cat([image, image_augmented])
                    target = torch.cat([target, target_augmented])

                # For numpy-version of VCSP
                # image = image.to(device)
                # target = target.long().to(device)

                optimizer.zero_grad()
                logits = F.interpolate(input=model(image), size=image.size()[2:4], mode="bilinear")
                try:
                    loss = criterion(logits, target)
                except RuntimeError:
                    torch.use_deterministic_algorithms(True, warn_only=True)
                    loss = criterion(logits, target)
                    torch.use_deterministic_algorithms(True)

                loss.backward()

                training_batches += target.shape[0]

                training_loss.append((loss.data * target.shape[0]).tolist())

                if options["clip_grad"] is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), options["clip_grad"])

                optimizer.step()

                if model_ema is not None:
                    model_ema.decay = ema_decay_schedule[it]
                    model_ema.update(model)

                # Write running loss
                i_board += 1

            logging.info("Training loss was: " + str(sum(training_loss) / training_batches))
            # Add train metrics to mlflow
            mlflow.log_metric("train_loss", value=sum(training_loss) / training_batches, step=epoch)

            ###############################################################
            # Start Evaluation                                            #
            ###############################################################
            if epoch % eval_every == 0 or epoch == 1:
                model.eval()

                val_loss = []
                val_batches = 0
                y_true_val = []
                y_predicted_val = []

                with torch.no_grad():
                    for image, target in tqdm(val_loader, desc="validating"):

                        image = image.to(device)
                        target = target.to(device)

                        logits = model(image)
                        logits = F.interpolate(input=logits, size=(target.shape[-2], target.shape[-1]), mode="bilinear")

                        try:
                            loss = criterion(logits, target)
                        except RuntimeError:
                            torch.use_deterministic_algorithms(True, warn_only=True)
                            loss = criterion(logits, target)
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

                        val_batches += target.shape[0]
                        val_loss.append((loss.data * target.shape[0]).tolist())
                        y_predicted_val += probs.argmax(1).tolist()
                        y_true_val += target.tolist()

                    y_predicted_val = np.asarray(y_predicted_val)
                    y_true_val = np.asarray(y_true_val)

                    ####################################################################
                    # Save Scores to the .log file and visualize also with tensorboard #
                    ####################################################################

                    acc_val = Evaluation(y_predicted_val, y_true_val)
                    if acc_val["subsetAcc"] > best_sub_acc:
                        best_sub_acc = acc_val["subsetAcc"]
                        best_sub_acc_epoch = epoch
                        logging.info(f"Save model with OA: {best_sub_acc:3f}")
                        model_dir = os.path.join(options["checkpoint_path"], options["run_name"])
                        os.makedirs(model_dir, exist_ok=True)
                        if os.path.exists(os.path.join(model_dir, "model.pth")):
                            os.remove(os.path.join(model_dir, "model.pth"))
                        torch.save(model.state_dict(), os.path.join(model_dir, "model.pth"))
                    elif epoch == options["epochs"]:
                        torch.save(model.state_dict(), os.path.join(model_dir, f"model-epoch-{epoch}.pth"))

                logging.info("\n")
                logging.info("Evaluating model..")
                logging.info("Val loss was: " + str(sum(val_loss) / val_batches))
                logging.info("RESULTS AFTER EPOCH " + str(epoch) + ": \n")
                logging.info("Evaluation: " + str(acc_val))

                # Add val metrics to mlflow
                mlflow.log_metric("val_loss", value=sum(val_loss) / val_batches, step=epoch)
                mlflow.log_metric("val_macro_prec", value=acc_val["macroPrec"], step=epoch)
                mlflow.log_metric("val_micro_prec", value=acc_val["microPrec"], step=epoch)
                mlflow.log_metric("val_weight_prec", value=acc_val["weightPrec"], step=epoch)
                mlflow.log_metric("val_macro_rec", value=acc_val["macroRec"], step=epoch)
                mlflow.log_metric("val_micro_rec", value=acc_val["microRec"], step=epoch)
                mlflow.log_metric("val_weight_rec", value=acc_val["weightRec"], step=epoch)
                mlflow.log_metric("val_macro_f1", value=acc_val["macroF1"], step=epoch)
                mlflow.log_metric("val_micro_f1", value=acc_val["microF1"], step=epoch)
                mlflow.log_metric("val_weight_f1", value=acc_val["weightF1"], step=epoch)
                mlflow.log_metric("val_subset_acc", value=acc_val["subsetAcc"], step=epoch)
                mlflow.log_metric("val_macro_iou", value=acc_val["IoU"], step=epoch)
                mlflow.log_metric("val_subset_acc_best", value=best_sub_acc, step=0)
                mlflow.log_metric("val_subset_acc_best_epoch", value=best_sub_acc_epoch, step=0)

                if scheduler_type == torch.optim.lr_scheduler.ReduceLROnPlateau.__name__:
                    scheduler.step(sum(val_loss) / val_batches)
                else:
                    scheduler.step()

                model.train()

            ###############################################################
            # Start EMA Evaluation                                            #
            ###############################################################

            if (epoch % eval_every == 0 or epoch == 1) and options["model_ema"] and options["model_ema_eval"]:

                logging.info("Saving models")
                model_dir = os.path.join(options["checkpoint_path"], str(epoch))
                os.makedirs(model_dir, exist_ok=True)
                torch.save(model_ema.ema.state_dict(), os.path.join(model_dir, "model_ema.pth"))

                val_loss_ema = []
                val_batches_ema = 0
                y_true_val_ema = []
                y_predicted_val_ema = []

                with torch.no_grad():
                    for image, target in tqdm(val_loader, desc="validating"):

                        image = image.to(device)
                        target = target.to(device)

                        logits = model_ema.ema(image)
                        logits = F.interpolate(input=logits, size=(target.shape[-2], target.shape[-1]), mode="bilinear")

                        loss = criterion(logits, target)

                        # Accuracy metrics only on annotated pixels
                        logits = torch.movedim(logits, (0, 1, 2, 3), (0, 3, 1, 2))
                        logits = logits.reshape((-1, options["output_channels"]))
                        target = target.reshape(-1)
                        mask = target != -1
                        logits = logits[mask]
                        target = target[mask]

                        probs = torch.nn.functional.softmax(logits, dim=1).cpu().numpy()
                        target = target.cpu().numpy()

                        val_batches_ema += target.shape[0]
                        val_loss_ema.append((loss.data * target.shape[0]).tolist())
                        y_predicted_val_ema += probs.argmax(1).tolist()
                        y_true_val_ema += target.tolist()

                    y_predicted_val_ema = np.asarray(y_predicted_val_ema)
                    y_true_val_ema = np.asarray(y_true_val_ema)

                    ####################################################################
                    # Save Scores to the .log file and visualize also with tensorboard #
                    ####################################################################

                    acc_val_ema = Evaluation(y_predicted_val_ema, y_true_val_ema)

                logging.info("\n")
                logging.info("Evaluating EMA model..")
                logging.info("val loss was: " + str(sum(val_loss_ema) / val_batches_ema))
                logging.info("RESULTS AFTER EPOCH " + str(epoch) + ": \n")
                logging.info("Evaluation: " + str(acc_val_ema))
        # mlflow.end_run()