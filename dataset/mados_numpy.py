import os
from dataclasses import dataclass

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


# Pixel-Level class distribution (total sum equals 1.0)
class_distr = torch.Tensor(
    [
        0.00336,
        0.00241,
        0.00336,
        0.00142,
        0.00775,
        0.18452,
        0.34775,
        0.20638,
        0.00062,
        0.1169,
        0.09188,
        0.01309,
        0.00917,
        0.00176,
        0.00963,
    ]
)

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


def get_band(path):
    return int(path.split("_")[-2])


class MADOSNumpy(Dataset):
    def __init__(self, path, splits=None, mode="train"):
        self.df = pd.read_csv(os.path.join(path, mode, "summary.csv"))
        self.X = []  # Loaded Images
        self.y = []  # Loaded Output masks
        with tqdm(self.df, desc="Load " + mode + " set to memory") as pbar:
            for index, row in self.df.iterrows():
                image = np.load(os.path.join(path, mode, row[Columns.IMAGES]))
                label = np.load(os.path.join(path, mode, row[Columns.LABELS]))
                self.X.append(image)
                self.y.append(label)
                pbar.update(1)

        self.X = np.stack(self.X)
        self.y = np.stack(self.y)

        # Categories from 1 to 0
        self.y = self.y - 1

        self.impute_nan = np.tile(bands_mean, (self.X.shape[-1], self.X.shape[-2], 1))
        self.mode = mode
        self.length = len(self.y)
        self.path = path
        self.input_size = 240

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index):
        image = self.X[index]
        target = self.y[index]

        image = np.moveaxis(image, [0, 1, 2], [2, 0, 1]).astype("float32")  # CxWxH to WxHxC

        nan_mask = np.isnan(image)
        image[nan_mask] = self.impute_nan[nan_mask]

        target = target[:, :, np.newaxis]

        if self.mode == "train":
            image, target = self.join_transform(image, target)

        image = (image.astype(np.float32).transpose(2, 0, 1).copy() - bands_mean.reshape(-1, 1, 1)) / bands_std.reshape(
            -1, 1, 1
        )
        target = target.squeeze()

        return image.copy(), target.copy()

    def join_transform(self, image, target):
        # Random Flip image
        f = [1, 0, -1, 2, 2][np.random.randint(0, 5)]  # [1, 0, -1, 2, 2]
        if f != 2:
            image = self.flip_array(image, f)
            target = self.flip_array(target, f)

        # Random Rotate (Only 0, 90, 180, 270)
        if np.random.random() < 0.8:
            k = np.random.randint(0, 4)  # [0, 1, 2, 3]
            image = np.rot90(image, k, (1, 0))  # clockwise
            target = np.rot90(target, k, (1, 0))

        return image, target

    @staticmethod
    def flip_array(array, flip_code):
        if flip_code != -1:
            array = np.flip(array, flip_code)
        elif flip_code == -1:
            array = np.flipud(array)
            array = np.fliplr(array)
        return array


###############################################################
# Weighting Function for Semantic Segmentation                #
###############################################################
def gen_weights(class_distribution, c=1.02):
    return 1 / torch.log(c + class_distribution)
