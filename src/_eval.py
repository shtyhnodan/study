import json
import logging
import os
import time
from dataclasses import dataclass
from glob import glob
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import rasterio
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src import ROOT_DIR
from src.dataset import MADOSNumpy as MADOS
from src.dataset.mados_numpy import Columns
from src.models import EncoderDecoder
from src.models.configs.fabric import ModelConfigFabric
from src.utils.assets import labels
from src.utils.metrics import confusion_matrix, evaluation
from src.utils.model_params import update_model_cfg
from src.utils.seed_manager import SeedManager

logging.basicConfig(
    filename=os.path.join(ROOT_DIR, "logs", "evaluating_encoder_decoder.log"),
    filemode="a",
    level=logging.INFO,
    format="%(name)s - %(levelname)s - %(message)s",
)
logging.info("*" * 10)


def get_band(path: str) -> int:
    """Extract band index from path.

    Args:
        path: File path containing band index (e.g., "image_5.npy")

    Returns:
        Band index as integer.
    """
    return int(path.split("_")[-2])


@dataclass(frozen=True)
class ModelPostProcessorMode:
    ORIGINAL: str = "original"
    ORIGINAL_WITH_BACKGROUND: str = "original_with_background"
    FULL: str = "full"


def _show_trelu_params(checkpoint: Dict[str, Any]):
    mask = list(filter(lambda k: k.endswith("r1") or k.endswith("r2"), checkpoint.keys()))
    for key in mask:
        logging.info(f"{key}: {checkpoint[key].item()}")
    logging.info(f"Avg 'r1': {sum(checkpoint[k].item() for k in mask if k.endswith('r1')) / (len(mask) / 2)}")
    logging.info(f"Avg 'r2': {sum(checkpoint[k].item() for k in mask if k.endswith('r2')) / (len(mask) / 2)}")
    exit()


class ModelPostProcessor:
    def __init__(self, mode: str, background_idx: int = 0):
        self.mode = mode
        self.background_idx = background_idx
        self.run_map = {
            ModelPostProcessorMode.ORIGINAL: self._original,
            ModelPostProcessorMode.ORIGINAL_WITH_BACKGROUND: self._original_with_background,
            ModelPostProcessorMode.FULL: self._full,
        }
        self.run_fn = self.run_map.get(self.mode)

    def __call__(self, target: torch.Tensor, prediction: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.run_fn(target, prediction)

    def _original(self, target: torch.Tensor, prediction: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mask = target != self.background_idx
        prediction = prediction[mask]
        target = target[mask]
        return target, prediction

    def _original_with_background(
        self, target: torch.Tensor, prediction: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        prediction += 1
        target += 1
        background = np.array([(prediction == i).sum().item() for i in range(prediction.max() + 1)]).argmax()
        prediction[prediction == background] = self.background_idx
        return target, prediction

    def _full(self, target: torch.Tensor, prediction: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        target += 1
        return target, prediction


def main(options: Dict[str, Any]) -> None:
    """Main evaluation function.

    Evaluates the model on the test set and generates metrics.

    Args:
        options: Dictionary containing evaluation options and arguments.
    """
    # TODO: debug only
    if options["attach_to_process"]:
        logging.info("PID:", os.getpid())  # Will output process ID, simplifying search
        time.sleep(10)  # Wait 15 seconds to join in time

    seed_manager = SeedManager(seed=7, deterministic=True)
    seed_manager.set_all_seeds()
    logging.info(f"Reproducibility: seed={seed_manager.seed}, deterministic={seed_manager.deterministic}")
    logging.info(
        f"cuDNN deterministic: {torch.backends.cudnn.deterministic}, benchmark: {torch.backends.cudnn.benchmark}"
    )

    # Construct Data loader
    dataset_test = MADOS(
        options["path"],
        mode=options["mode"],
        use_background=options["use_negative_slope"],
        lazy=options["lazy_load"],
    )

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
        # _show_trelu_params(checkpoint)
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
    assert len(models_list) == 1
    y_true = []
    y_predicted = []

    model_post_processor = ModelPostProcessor(
        mode=options["model_post_process_mode"], background_idx=options["background_idx"]
    )

    with torch.no_grad():
        if not options["skip_eval"]:
            for image, target in tqdm(test_loader, desc="testing"):

                image = image.to(device)
                target = target.to(device)

                seed_manager.set_all_seeds(log_seed_status=False)

                for model in models_list:
                    logits = model(image)

                    # Accuracy metrics only on annotated pixels
                    probs = torch.nn.functional.softmax(logits, dim=1)
                    predictions = probs.argmax(1)

                target, predictions = target.reshape(-1), predictions.reshape(-1)
                target, predictions = model_post_processor(target=target, prediction=predictions)
                target, predictions = predictions.cpu().numpy(), target.cpu().numpy()

                y_predicted += predictions.tolist()
                y_true += target.tolist()

            ####################################################################
            # Save Scores to the .log file                                     #
            ####################################################################
            y_predicted = np.array(y_predicted)
            y_true = np.array(y_true)
            acc = evaluation(y_predicted, y_true)
            logging.info("\n")
            logging.info("STATISTICS: \n")
            logging.info("Evaluation: " + str(acc))
            if model_post_processor.mode in [
                ModelPostProcessorMode.ORIGINAL_WITH_BACKGROUND,
                ModelPostProcessorMode.FULL,
            ]:
                labels.insert(0, "Background")
            conf_mat = confusion_matrix(y_true, y_predicted, labels, options["results_percentage"])
            logging.info("Confusion Matrix:  \n" + str(conf_mat.to_string()))

        seed_manager.set_all_seeds(log_seed_status=False)

        if options["predict_masks"]:
            # Create dataset without masks (we only need images and paths)
            # Assume you have a column "images" with paths to .npy files
            df_test = dataset_test.df

            for idx in tqdm(range(len(dataset_test)), desc="Generating masks"):
                image, _ = dataset_test[idx]  # image already normalized, shape (C,H,W)
                crop_name = Path(df_test.iloc[idx][Columns.IMAGES]).stem  # name without extension

                image = torch.tensor(image).unsqueeze(0).to(device)
                with torch.no_grad():
                    logits = model(image)
                    pred = torch.softmax(logits, dim=1).argmax(1) + 1  # shift classes

                pred_np = pred.squeeze().cpu().numpy().astype("uint8")

                # Save to GeoTIFF (without real georeferencing, as in original code)
                output_path = os.path.join(options["gen_masks_path"], crop_name + "_marinext.tif")
                if not os.path.exists(os.path.dirname(output_path)):
                    os.makedirs(os.path.dirname(output_path))
                with rasterio.open(
                    output_path, "w", driver="GTiff", height=240, width=240, count=1, dtype="uint8", crs="+proj=latlong"
                ) as dst:
                    dst.write_band(1, pred_np)
