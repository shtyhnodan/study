import logging
import os
import sys
from glob import glob
from os.path import dirname as up

import numpy as np
import rasterio
import torch
import torchvision.transforms as transforms
from rasterio.enums import Resampling
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.configs.fabric import ModelConfigFabric

sys.path.append(up(os.path.abspath(__file__)))
import json
from pathlib import Path
from typing import Any, Dict

from dataset.mados_numpy import MADOSNumpy as MADOS
from dataset.mados_numpy import bands_mean, bands_std
from models.encoder_decoder import EncoderDecoder
from models.registry import MODELS
from utils.assets import labels
from utils.metrics import confusion_matrix, evaluation
from utils.model_params import update_model_cfg
from utils.seed_manager import SeedManager

root_path = up(os.path.abspath(__file__))
MODELS.discover(start_path=Path(__file__).parent / "models", package_name="models")

logging.basicConfig(
    filename=os.path.join(root_path, "logs", "evaluating_encoder_decoder.log"),
    filemode="a",
    level=logging.INFO,
    format="%(name)s - %(levelname)s - %(message)s",
)
logging.info("*" * 10)


def get_band(path):
    return int(path.split("_")[-2])


def _show_trelu_params(checkpoint: Dict[str, Any]):
    mask = list(filter(lambda k: k.endswith("r1") or k.endswith("r2"), checkpoint.keys()))
    for key in mask:
        logging.info(f"{key}: {checkpoint[key].item()}")
    logging.info(f"Avg 'r1': {sum(checkpoint[k].item() for k in mask if k.endswith('r1')) / (len(mask) / 2)}")
    logging.info(f"Avg 'r2': {sum(checkpoint[k].item() for k in mask if k.endswith('r2')) / (len(mask) / 2)}")
    exit()


def main(options):
    seed_manager = SeedManager(seed=7, deterministic=True)
    seed_manager.set_all_seeds()
    logging.info(f"Reproducibility: seed={seed_manager.seed}, deterministic={seed_manager.deterministic}")
    logging.info(
        f"cuDNN deterministic: {torch.backends.cudnn.deterministic}, benchmark: {torch.backends.cudnn.benchmark}"
    )

    # Transformations
    transform_test = transforms.Compose([transforms.ToTensor()])
    standardization = transforms.Normalize(bands_mean, bands_std)

    splits_path = os.path.join(options["path"], "splits")

    # Construct Data loader
    dataset_test = MADOS(options["path"], splits_path, options["split"])

    test_loader = DataLoader(
        dataset_test,
        batch_size=options["batch"],
        num_workers=options["num_workers"],
        pin_memory=options["pin_memory"],
        prefetch_factor=options["prefetch_factor"],
        persistent_workers=options["persistent_workers"],
        shuffle=False,
    )

    # Use gpu or cpu
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    models_list = []

    if os.path.isdir(options["model_path"]):
        models_files = glob(os.path.join(options["model_path"], "*.pth"))
    else:
        models_files = [options["model_path"]]
    for model_file in models_files:

        config_name = options["config_name"]
        cfg = ModelConfigFabric.create(name=config_name)

        # Update cfg by options
        if options["model_params"]:
            new_model_params = json.loads(options["model_params"])
            cfg = update_model_cfg(cfg=cfg, new_info=new_model_params)

        model = EncoderDecoder(cfg=cfg)
        model.to(device)

        # Load model from specific epoch to continue the training or start the evaluation
        logging.info("Loading model files from folder: %s" % model_file)

        checkpoint = torch.load(model_file, map_location=device)
        _show_trelu_params(checkpoint)
        checkpoint = {
            k.replace("decoder", "decode_head"): v
            for k, v in checkpoint.items()
            if ("proj1" not in k) and ("proj2" not in k)
        }
        model.load_state_dict(checkpoint)

        del checkpoint  # dereference
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if torch.mps.is_available():
            torch.mps.empty_cache()

        model.eval()
        models_list.append(model)

    y_true = []
    y_predicted = []

    with torch.no_grad():
        for image, target in tqdm(test_loader, desc="testing"):

            image = image.to(device)
            target = target.to(device)

            seed_manager.set_all_seeds(log_seed_status=False)

            for model in models_list:
                logits = model(image)
                logits = F.interpolate(input=logits, size=(target.shape[-2], target.shape[-1]), mode="bilinear")

                # Accuracy metrics only on annotated pixels
                probs = torch.nn.functional.softmax(logits, dim=1)
                predictions = probs.argmax(1)

            predictions = predictions.reshape(-1)
            target = target.reshape(-1)
            mask = target != -1

            predictions = predictions[mask].cpu().numpy()
            target = target[mask]

            target = target.cpu().numpy()

            y_predicted += predictions.tolist()
            y_true += target.tolist()

        ####################################################################
        # Save Scores to the .log file                                     #
        ####################################################################
        acc = evaluation(y_predicted, y_true)
        logging.info("\n")
        logging.info("STATISTICS: \n")
        logging.info("Evaluation: " + str(acc))
        conf_mat = confusion_matrix(y_true, y_predicted, labels, options["results_percentage"])
        logging.info("Confusion Matrix:  \n" + str(conf_mat.to_string()))

        seed_manager.set_all_seeds(log_seed_status=False)

        if options["predict_masks"]:

            path = options["path"]
            tiles = glob(os.path.join(path, "*"))
            ROIs_split = np.genfromtxt(os.path.join(splits_path, options["split"] + "_X.txt"), dtype="str")

            impute_nan = np.tile(bands_mean, (240, 240, 1))

            for tile in tqdm(tiles, desc="testing"):

                # Get the number of different crops for the specific tile
                splits = [f.split("_cl_")[-1] for f in glob(os.path.join(tile, "10", "*_cl_*"))]

                for crop in splits:
                    crop_name = os.path.basename(tile) + "_" + crop.split(".tif")[0]

                    if crop_name in ROIs_split:

                        # Load Input Images
                        # Get the bands for the specific crop
                        all_bands = glob(os.path.join(tile, "*", "*L2R_rhorc*_" + crop))
                        all_bands = sorted(all_bands, key=get_band)

                        ################################
                        # Upsample the bands #
                        ################################
                        current_image = []
                        for c, band in enumerate(all_bands, 1):
                            upscale_factor = int(os.path.basename(os.path.dirname(band))) // 10

                            with rasterio.open(band, mode="r") as src:
                                tags = src.tags().copy()
                                meta = src.meta
                                dtype = src.read(1).dtype
                                current_image.append(
                                    src.read(
                                        1,
                                        out_shape=(int(src.height * upscale_factor), int(src.width * upscale_factor)),
                                        resampling=Resampling.nearest,
                                    ).copy()
                                )

                        image = np.stack(current_image)
                        image = np.moveaxis(image, (0, 1, 2), (2, 0, 1))

                        os.makedirs(options["gen_masks_path"], exist_ok=True)

                        output_image = os.path.join(
                            options["gen_masks_path"], os.path.basename(crop_name).split(".tif")[0] + "_marinext.tif"
                        )

                        # Update meta to reflect the number of layers
                        meta.update(count=1)

                        # Write it
                        with rasterio.open(
                            output_image,
                            "w",
                            driver="GTiff",
                            height=image.shape[0],
                            width=image.shape[1],
                            count=1,
                            dtype=image.dtype,
                            crs="+proj=latlong",
                        ) as dst:  # non-georeferenced (just to be recognised from gis)
                            # Preprocessing before prediction
                            nan_mask = np.isnan(image)
                            image[nan_mask] = impute_nan[nan_mask]

                            image = transform_test(image)

                            image = standardization(image)

                            image = image.unsqueeze(0)

                            # Image to Cuda if exist
                            image = image.to(device)

                            all_predictions = []
                            for model in models_list:
                                # Predictions
                                logits = model(image)
                                logits = F.upsample(input=logits, size=(240, 240), mode="bilinear")

                                predictions = torch.nn.functional.softmax(logits.detach(), dim=1)

                                predictions = predictions.argmax(1) + 1

                            predictions = predictions.squeeze().cpu().numpy()
                            # Write the mask with georeference
                            dst.write_band(1, predictions.astype(dtype).copy())  # In order to be in the same dtype
                            dst.update_tags(**tags)
