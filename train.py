import argparse
import ast
import json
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
from models.encoder_decoder import EncoderDecoder
from models.registry import MODELS
from utils.assets import bool_flag, cosine_scheduler
from utils.metrics import Evaluation
from utils.vscp import VSCP

MODELS.discover(start_path=Path(__file__).parent / "models", package_name="models")
mlflow.set_tracking_uri("file:./mlruns")

root_path = up(os.path.abspath(__file__))
if not os.path.exists(os.path.join(root_path, "logs")):
    os.makedirs(os.path.join(root_path, "logs"))
time_now = str(time())
logging.basicConfig(
    filename=os.path.join(root_path, "logs", "log_marinext_" + time_now + ".log"),
    filemode="a",
    level=logging.INFO,
    format="%(name)s - %(levelname)s - %(message)s",
)
logging.info("*" * 10)


def seed_all(seed):
    # Pytorch Reproducibility
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    elif torch.mps.is_available():
        torch.mps.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def seed_worker(worker_id):
    # DataLoader Workers Reproducibility
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


###############################################################
# Training                                                    #
###############################################################


def main(options):
    # Reproducibility
    # Limit the number of sources of nondeterministic behavior
    seed_all(0)
    g = torch.Generator()
    g.manual_seed(0)

    # Tensorboard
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
        drop_last=True,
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
    )

    # Use gpu or cpu
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    config_name = options["config_name"]
    model = EncoderDecoder(cfg=ModelConfigFabric.create(name=config_name) if config_name else None)
    model.to(device)

    if options["compile_mode"]:
        print("Compiling model ...")
        torch.set_float32_matmul_precision('high')
        model = torch.compile(model, mode=options["compile_mode"])
        print("OK")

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

    optimizer = torch.optim.Adam(model.parameters(), lr=options["lr"], weight_decay=options["decay"])

    # My custom update
    # decay, no_decay = [], []
    # for name, p in model.named_parameters():
    #     if 'r1' in name or 'r2' in name:
    #         no_decay.append(p)
    #     else:
    #         decay.append(p)
    # optimizer = torch.optim.SGD([
    #     {'params': decay, 'weight_decay': 1e-4},
    #     {'params': no_decay, 'weight_decay': 0.0, 'lr': options * 5}  # можно дать больший lr
    # ], lr=base_lr, momentum=0.9)

    # Learning Rate scheduler
    if options["reduce_lr_on_plateau"] == 1:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=options["factor"],
            patience=options["patience"],
        )
    else:
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, options["lr_steps"], gamma=0.1)

    # Start training
    start = options["resume_from_epoch"] + 1
    epochs = options["epochs"]
    eval_every = options["eval_every"]

    # Add params to mlflow
    # mlflow.set_tag("mlflow.runName", options["experiment_name"])
    if mlflow.get_experiment_by_name(options["experiment_name"]) is None:
        mlflow.create_experiment(options["experiment_name"])
    mlflow.log_params(options)

    # Write model-graph to Tensorboard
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

                if options["vscp"]:

                    image_augmented, target_augmented = VSCP(image.cpu().numpy(), target.cpu().numpy())

                    image = torch.cat([image, torch.tensor(image_augmented).to(image.device)])
                    target = torch.cat([target, torch.tensor(target_augmented).to(target.device)])

                image = image.to(device)
                target = target.long().to(device)

                optimizer.zero_grad()

                logits = F.interpolate(input=model(image), size=image.size()[2:4], mode="bilinear")

                loss = criterion(logits, target)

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

            logging.info("Saving models")
            model_dir = os.path.join(options["checkpoint_path"], str(epoch))
            os.makedirs(model_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(model_dir, "model.pth"))
            # Add model info to mlflow
            # mlflow.log_artifacts(os.path.join(model_dir, f'model_epoch_{epoch}.pth'))

            ###############################################################
            # Start Evaluation                                            #
            ###############################################################
            if epoch % eval_every == 0 or epoch == 1:
                model.eval()

                val_loss = []
                val_batches = 0
                y_true_val = []
                y_predicted_val = []

                seed_all(0)

                with torch.no_grad():
                    for image, target in tqdm(val_loader, desc="validating"):

                        image = image.to(device)
                        target = target.to(device)

                        logits = model(image)
                        logits = F.upsample(input=logits, size=(target.shape[-2], target.shape[-1]), mode="bilinear")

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

                if options["reduce_lr_on_plateau"] == 1:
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

                seed_all(0)

                with torch.no_grad():
                    for image, target in tqdm(val_loader, desc="validating"):

                        image = image.to(device)
                        target = target.to(device)

                        logits = model_ema.ema(image)
                        logits = F.upsample(input=logits, size=(target.shape[-2], target.shape[-1]), mode="bilinear")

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


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    # Options
    parser.add_argument("--path", default="./data/MADOS/numpy", help="Path of the images")

    parser.add_argument("--mode", default="train", help="select between train or test ")
    parser.add_argument("--epochs", default=120, type=int, help="Number of epochs to run")
    parser.add_argument("--batch", default=8, type=int, help="Batch size")
    parser.add_argument("--resume_from_epoch", default=0, type=int, help="load model from previous epoch")

    parser.add_argument("--input_channels", default=11, type=int, help="Number of input bands")
    parser.add_argument("--output_channels", default=15, type=int, help="Number of output classes")
    parser.add_argument("--weight_param", default=1.03, type=float, help="Weighting parameter for Loss Function")

    # Optimization
    parser.add_argument("--vscp", type=bool_flag, default=True)
    parser.add_argument("--label_smoothing", default=0.0, type=float, help="Label smoothing")
    parser.add_argument("--clip_grad", default=None, type=float, help="Gradient Cliping")
    parser.add_argument("--lr", default=1e-3, type=float, help="learning rate")
    parser.add_argument("--decay", default=0, type=float, help="learning rate decay")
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
    parser.add_argument("--pin_memory", default=True, type=bool_flag, help="Use pinned memory or not")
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
    parser.add_argument("--compile_mode", default=None, type=str, help="Compile model or not")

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

    main(options)
