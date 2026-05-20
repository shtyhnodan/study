"""Metrics utilities for image segmentation and multi-label classification."""

from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np
import pandas as pd
import sklearn.metrics as metr
from sklearn.metrics import accuracy_score, f1_score, jaccard_score, precision_score, recall_score


@dataclass(frozen=True)
class Metrics:
    """String constants for metric names."""

    VAL_MACRO_PREC: str = "val_macro_prec"
    VAL_MICRO_PREC: str = "val_micro_prec"
    VAL_WEIGHT_PREC: str = "val_weight_prec"
    VAL_MACRO_REC: str = "val_macro_rec"
    VAL_MICRO_REC: str = "val_micro_rec"
    VAL_WEIGHT_REC: str = "val_weight_rec"
    VAL_MACRO_F1: str = "val_macro_f1"
    VAL_MICRO_F1: str = "val_micro_f1"
    VAL_WEIGHT_F1: str = "val_weight_f1"
    VAL_SUBSET_ACC: str = "val_subset_acc"
    VAL_MACRO_IOU: str = "val_macro_iou"
    VAL_MICRO_IOU: str = "val_micro_iou"
    VAL_WEIGHT_IOU: str = "val_weight_iou"


pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)


def evaluation(y_predicted: np.ndarray, y_true: np.ndarray) -> Dict[str, float]:
    """Evaluate pixel-level semantic segmentation using multiple metrics.

    Computes precision, recall, F1-score (macro/micro/weighted), accuracy,
    and IoU (Jaccard index) for each averaging strategy.

    Args:
        y_predicted: Predicted class labels, shape (N, H, W) or batch of images.
        y_true: Ground truth labels, shape (N, H, W) or batch of images.

    Returns:
        Dictionary with metric names (from Metrics class) as keys and values.
    """

    micro_prec = precision_score(y_true, y_predicted, average="micro")
    macro_prec = precision_score(y_true, y_predicted, average="macro")
    weight_prec = precision_score(y_true, y_predicted, average="weighted")

    micro_rec = recall_score(y_true, y_predicted, average="micro")
    macro_rec = recall_score(y_true, y_predicted, average="macro")
    weight_rec = recall_score(y_true, y_predicted, average="weighted")

    macro_f1 = f1_score(y_true, y_predicted, average="macro")
    micro_f1 = f1_score(y_true, y_predicted, average="micro")
    weight_f1 = f1_score(y_true, y_predicted, average="weighted")

    subset_acc = accuracy_score(y_true, y_predicted)

    iou_macro = jaccard_score(y_true, y_predicted, average="macro")
    iou_micro = jaccard_score(y_true, y_predicted, average="micro")
    iou_weight = jaccard_score(y_true, y_predicted, average="weighted")

    info = {
        Metrics.VAL_MACRO_PREC: macro_prec,
        Metrics.VAL_MICRO_PREC: micro_prec,
        Metrics.VAL_WEIGHT_PREC: weight_prec,
        Metrics.VAL_MACRO_REC: macro_rec,
        Metrics.VAL_MICRO_REC: micro_rec,
        Metrics.VAL_WEIGHT_REC: weight_rec,
        Metrics.VAL_MACRO_F1: macro_f1,
        Metrics.VAL_MICRO_F1: micro_f1,
        Metrics.VAL_WEIGHT_F1: weight_f1,
        Metrics.VAL_SUBSET_ACC: subset_acc,
        Metrics.VAL_MACRO_IOU: iou_macro,
        Metrics.VAL_MICRO_IOU: iou_micro,
        Metrics.VAL_WEIGHT_IOU: iou_weight,
    }

    return info


def confusion_matrix(
    y_gt: np.ndarray,
    y_pred: np.ndarray,
    labels: Sequence[int],
    percentage: bool = False,
) -> pd.DataFrame:
    """Create a confusion matrix with aggregated statistics.

    Computes precision, recall per-class and macro-averaged metrics,
    adds overall accuracy and IoU to the last rows.

    Args:
        y_gt: Ground truth labels, shape (N_samples, N_classes) for multi-label
              or (N,) for single-label.
        y_pred: Predicted labels, same shape as y_gt.
        labels: List of class indices (sorted in ascending order).
        percentage: If True, metrics are shown as 0-100%, else raw values.

    Returns:
        DataFrame with labels as row index and statistics as column headers.
        Columns: [Sum, Class0, Class1, ..., Sum, IoU, Precision, F1-score]=
    """

    # Compute metrics
    cm = metr.confusion_matrix(y_gt, y_pred)
    f1_macro = metr.f1_score(y_gt, y_pred, average="macro")
    mRec = metr.recall_score(y_gt, y_pred, average="macro")
    OA = metr.accuracy_score(y_gt, y_pred)
    UA = metr.precision_score(y_gt, y_pred, average=None)
    Rec = metr.recall_score(y_gt, y_pred, average=None)
    f1 = metr.f1_score(y_gt, y_pred, average=None)
    IoC = metr.jaccard_score(y_gt, y_pred, average=None)
    mIoC = metr.jaccard_score(y_gt, y_pred, average="macro")

    # confusion matrix
    sz1, sz2 = cm.shape
    cm_with_stats = np.zeros((sz1 + 4, sz2 + 2))
    cm_with_stats[0:-4, 0:-2] = cm
    cm_with_stats[-3, 0:-2] = np.round(100 * IoC, 1)
    cm_with_stats[-2, 0:-2] = np.round(100 * UA, 1)
    cm_with_stats[-1, 0:-2] = np.round(100 * f1, 1)
    cm_with_stats[0:-4, -1] = np.round(100 * Rec, 1)

    cm_with_stats[-4, 0:-2] = np.sum(cm, axis=0)
    cm_with_stats[0:-4, -2] = np.sum(cm, axis=1)

    # convert to list
    cm_list = cm_with_stats.tolist()

    # first row
    first_row = []
    first_row.extend(labels)
    first_row.append("Sum")
    first_row.append("Recall")

    # first col
    first_col = []
    first_col.extend(labels)
    first_col.append("Sum")
    first_col.append("IoU")
    first_col.append("Precision")
    first_col.append("F1-score")

    # fill rest of the text
    idx = 0
    for sublist in cm_list:
        if idx == sz1:
            sublist[-2] = "mRec:"
            sublist[-1] = round(100 * mRec, 1)
            cm_list[idx] = sublist
        elif idx == sz1 + 1:
            sublist[-2] = "mIoU:"
            sublist[-1] = round(100 * mIoC, 1)
            cm_list[idx] = sublist

        elif idx == sz1 + 2:
            sublist[-2] = "OA:"
            sublist[-1] = round(100 * OA, 1)
            cm_list[idx] = sublist

        elif idx == sz1 + 3:
            cm_list[idx] = sublist
            sublist[-2] = "F1-macro:"
            sublist[-1] = round(100 * f1_macro, 1)
        idx += 1

    conf_array = np.array(cm_list)
    if percentage:
        temp = conf_array[:-4, :].astype(float)
        conf_array[:-4, :-2] = (100 * temp[:, :-2] / temp[:, -2].reshape(-1, 1)).round(1).astype(str)

    # Convert to data frame
    df = pd.DataFrame(conf_array)
    df.columns = first_row
    df.index = first_col

    return df
