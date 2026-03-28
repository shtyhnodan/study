from typing import Tuple

import numpy as np
import torch


def VSCP(image, target):

    n_augmented = image.shape[0] // 2

    image_temp = image[: n_augmented * 2, :, :, :].copy()
    target_temp = target[: n_augmented * 2, :, :].copy()

    image_augmented = []
    target_augmented = []
    for i in range(n_augmented):

        image_temp[i, :, target_temp[i + n_augmented, :, :] != -1] = image_temp[
            i + n_augmented, :, target_temp[i + n_augmented, :, :] != -1
        ]
        image_augmented.append(image_temp[i, :, :].copy())

        target_temp[i, target_temp[i + n_augmented, :, :] != -1] = target_temp[
            i + n_augmented, target_temp[i + n_augmented, :, :] != -1
        ]
        target_augmented.append(target_temp[i, :, :].copy())

    image_augmented = np.stack(image_augmented)
    target_augmented = np.stack(target_augmented)

    return image_augmented, target_augmented


def VSCP_torch(image: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    n_total = image.shape[0]
    n_augmented = n_total // 2
    img1 = image[:n_augmented].clone()
    img2 = image[n_augmented : n_augmented * 2]
    tgt1 = target[:n_augmented].clone()
    tgt2 = target[n_augmented : n_augmented * 2]
    mask = tgt2 != -1
    tgt1[mask] = tgt2[mask]
    mask_img = mask.unsqueeze(1).expand_as(img1)
    img1[mask_img] = img2[mask_img]

    return img1, tgt1
