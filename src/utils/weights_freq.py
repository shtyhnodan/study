from typing import List

import numpy as np


def class_weights(data: np.ndarray, smoothing: float = None, normalization: bool = False) -> List[float]:
    list_cls_freq = []
    for cls in range(data.max() + 1):
        # TODO: check values
        cls_maps = np.any(data == cls, axis=(1, 2)).nonzero()[0].sum()
        cls_total_pxls = np.sum(data == cls)
        cls_freq = cls_total_pxls / (cls_maps * data.shape[1] * data.shape[2])
        list_cls_freq.append(cls_freq)
    list_cls_freq = np.stack(list_cls_freq)
    if not smoothing:
        median_freq = np.median(list_cls_freq)
        result = median_freq / list_cls_freq
    else:
        result = 1.0 / (np.log(smoothing + list_cls_freq))
    if normalization:
        result /= result.mean()
    return result.tolist()


def compute_weights(data, use_log=False, smoothing=1.0, max_weight=10):
    total_pixels = data.shape[0] * data.shape[1] * data.shape[2]
    counts = np.bincount(data.ravel(), minlength=data.max() + 1)
    freq = counts / total_pixels
    freq = np.maximum(freq, 1e-8)
    if use_log:
        weights = 1.0 / (np.log(smoothing + freq))
    else:
        median_freq = np.median(freq[freq > 0])
        weights = median_freq / freq
    weights = np.clip(weights, 1.0 / max_weight, max_weight)
    weights /= weights.mean()
    return weights


if __name__ == "__main__":
    from dataset.mados_numpy import MADOSNumpy

    train_dataset = MADOSNumpy(
        path="/Users/egormihno/Develop/Python/My/MyMados/data/MADOS/numpy",
        mode="train",
        use_background=False,
        lazy=False,
    )
    # foreground_count = (train_dataset.targets != 0).sum()
    # background_count = (train_dataset.targets == 0).sum()
    # weights = compute_weights(data=train_dataset.targets, use_log=False, smoothing=1.0, max_weight=10)
    weights = class_weights(data=train_dataset._targets, smoothing=1.0, normalization=True)
    print(weights)
