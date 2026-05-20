from typing import Tuple

import numpy as np
import torch


def vscp_torch(
    image: np.ndarray, target: np.ndarray, background: int = -1, replace_ratio: float = 0.5
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    In-place VSCP augmentation. Fixed batch size.
    Pastes foreground from the first half onto the second half.
    """
    n_total = image.shape[0]
    n_aug = int(n_total * replace_ratio)
    if not (n_aug == 0 or n_total < n_aug * 2):
        img_src = image[:n_aug]
        tgt_src = target[:n_aug]
        img_dst = image[n_aug : n_aug * 2]
        tgt_dst = target[n_aug : n_aug * 2]
        fg_mask = tgt_src != background  # [n_aug, H, W]
        fg_mask_ch = np.expand_dims(fg_mask, axis=1)  # [n_aug, 1, H, W]
        target[n_aug : n_aug * 2] = np.where(fg_mask, tgt_src, tgt_dst)
        image[n_aug : n_aug * 2] = np.where(fg_mask_ch, img_src, img_dst)
    return torch.as_tensor(image), torch.as_tensor(target)
