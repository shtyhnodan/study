import os
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm


@dataclass(frozen=True)
class Columns:
    INDEX: str = "index"
    IMAGES: str = "images"
    LABELS: str = "labels"


bands_mean = np.array(
    [
        0.0582676,
        0.05223386,
        0.04381474,
        0.0357083,
        0.03412902,
        0.03680401,
        0.03999107,
        0.03566642,
        0.03965081,
        0.0267993,
        0.01978944,
    ]
).astype("float32")

bands_std = np.array(
    [
        0.03240627,
        0.03432253,
        0.0354812,
        0.0375769,
        0.03785412,
        0.04992323,
        0.05884482,
        0.05545856,
        0.06423746,
        0.04211187,
        0.03019115,
    ]
).astype("float32")


def get_band(path: str) -> int:
    """Extract band number from image filename.

    Args:
        path: Image filename containing band number

    Returns:
        Band number as integer

    Example:
        >>> get_band("band_0123_image.npy")
        123
    """
    return int(path.split("_")[-2])


FLIP_CODES = [1, 0, -1, 2, 2]  # [horizontal, vertical, both, both, identity]


class MADOSNumpy(Dataset):
    """PyTorch Dataset for MADOS satellite imagery with optional lazy-loading.

    Args:
        path: Path to dataset directory
        mode: Dataset split ('train', 'val', 'test')
        use_background: Whether to include background class (0)
        lazy: If False, load all samples to memory at init (default: True)

    Returns:
        Tuple of (image: np.ndarray, target: np.ndarray)
    """

    def __init__(
        self,
        path: str,
        mode: str = "train",
        use_background: bool = False,
        lazy: bool = True,
    ):
        self.use_background = use_background
        self.lazy = lazy
        self.mode = mode
        self.input_size = 240
        self.nan_fill_value = np.tile(bands_mean, (self.input_size, self.input_size, 1))

        self.df = pd.read_csv(os.path.join(path, mode, "summary.csv"))
        self.path = path

        if self.lazy:
            self._images, self._targets = [], []
        else:
            self._images, self._targets = self._load_to_memory(mode=mode)

    def _load_to_memory(self, mode: str) -> Tuple[np.ndarray, np.ndarray]:
        images, targets = [], []
        desc = f"Load {mode} set to memory"
        with tqdm(self.df, desc=desc) as pbar:
            for index, row in self.df.iterrows():
                images.append(self._load_image(image_filename=row[Columns.IMAGES]))
                targets.append(self._load_target(target_filename=row[Columns.LABELS]))
                pbar.update(1)
        return np.stack(images), np.stack(targets)

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.df)

    def __getitem__(self, index: int) -> Tuple[np.ndarray, np.ndarray]:
        """Get a single sample by index.

        Args:
            index: Sample index

        Returns:
            Tuple of (image: np.ndarray, target: np.ndarray)
        """
        if self.lazy:
            row = self.df.iloc[index]
            image = self._load_image(image_filename=row[Columns.IMAGES])
            target = self._load_target(target_filename=row[Columns.LABELS])
        else:
            image = self._images[index]
            target = self._targets[index]

        if self.mode == "train":
            image, target = self.join_transform(image=image, target=target)

        image = (image.astype(np.float32).transpose(2, 0, 1).copy() - bands_mean.reshape(-1, 1, 1)) / bands_std.reshape(
            -1, 1, 1
        )
        target = target.squeeze()

        return image.copy(), target.copy()

    def _load_image(self, image_filename: str) -> np.ndarray:
        """Load image from disk.

        Args:
            image_filename: Path to the image file

        Returns:
            Loaded image (HxWxC)
        """
        image = np.load(os.path.join(self.path, self.mode, image_filename))
        image = np.moveaxis(image, [0, 1, 2], [2, 0, 1]).astype("float32")
        nan_mask = np.isnan(image)
        image[nan_mask] = self.nan_fill_value[nan_mask]
        return image

    def _load_target(self, target_filename: str) -> np.ndarray:
        """Load target from disk.

        Args:
            target_filename: Path to the label file

        Returns:
            Loaded label (HxWxC)
        """
        label = np.load(os.path.join(self.path, self.mode, target_filename))
        label = label[:, :, np.newaxis]
        if not self.use_background:
            label -= 1
        return label

    def join_transform(self, image: np.ndarray, target: np.ndarray):
        """Apply random augmentations to image and target.

        Args:
            image: Input image (HxWxC)
            target: Target mask (HxW)

        Returns:
            Augmented image and target
        """
        # Random Flip image
        f = FLIP_CODES[np.random.randint(0, 5)]
        if f != 2:
            image = self.flip_array(image, f)
            target = self.flip_array(target, f)

        # Random Rotate (Only 0, 90, 180, 270)
        if np.random.random() < 0.8:
            k = np.random.randint(0, 4)
            image = np.rot90(image, k, (1, 0))
            target = np.rot90(target, k, (1, 0))

        return image, target

    @staticmethod
    def flip_array(array: np.ndarray, flip_code: int) -> np.ndarray:
        """Flip array along specified axes.

        Args:
            array: Input array
            flip_code: Flip code (0: horizontal, 1: vertical, 2: both, -1: both)

        Returns:
            Flipped array
        """
        if flip_code == -1:
            # Flip both horizontal and vertical axes
            array = np.fliplr(np.flipud(array))
        else:
            array = np.flip(array, flip_code)
        return array


###############################################################
# Weighting Function for Semantic Segmentation                #
###############################################################
def gen_weights(class_distribution: torch.Tensor, c: float = 1.02) -> torch.Tensor:
    """Generate class balancing weights for semantic segmentation.

    Weights are inversely proportional to log of class distribution.
    Higher weights are assigned to underrepresented classes.

    Args:
        class_distribution: Tensor of class frequencies (sum = 1.0)
        c: Smoothing constant to prevent division by zero (default: 1.02)

    Returns:
        Tensor of class weights (higher = more underrepresented class)
    """
    return 1 / torch.log(c + class_distribution)
