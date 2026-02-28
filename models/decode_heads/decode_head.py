from abc import ABCMeta, abstractmethod
from functools import wraps

import torch
import torch.nn as nn
import torch.nn.functional as F


def auto_fp16(func):
    @wraps(func)
    def wrapper(self, *args, **kwargs):
        device = next(self.parameters()).device
        with torch.autocast(device_type=device.type, dtype=torch.float16):
            return func(self, *args, **kwargs)

    return wrapper


class BaseDecodeHead(nn.Module, metaclass=ABCMeta):
    def __init__(
        self,
        in_channels,
        channels,
        num_classes,
        dropout_ratio=0.1,
        conv_cfg=None,
        norm_cfg=None,
        act_cfg=dict(type="ReLU", inplace=True),
        in_index=-1,
        input_transform=None,
        loss_decode=None,  # Теперь ожидаем nn.Module или список
        ignore_index=255,
        align_corners=False,
    ):
        super(BaseDecodeHead, self).__init__()

        self._init_inputs(in_channels, in_index, input_transform)
        self.channels = channels
        self.num_classes = num_classes
        self.dropout_ratio = dropout_ratio
        self.in_index = in_index
        self.ignore_index = ignore_index
        self.align_corners = align_corners
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg

        if loss_decode is None:
            self.loss_decode = nn.CrossEntropyLoss(ignore_index=ignore_index)
        else:
            self.loss_decode = loss_decode

        self.conv_seg = nn.Conv2d(channels, num_classes, kernel_size=1)

        if dropout_ratio > 0:
            self.dropout = nn.Dropout2d(dropout_ratio)
        else:
            self.dropout = None

    def _init_inputs(self, in_channels, in_index, input_transform):
        if input_transform is not None:
            assert input_transform in ["resize_concat", "multiple_select"]
        self.input_transform = input_transform
        self.in_index = in_index

        if input_transform is not None:
            assert isinstance(in_channels, (list, tuple))
            assert isinstance(in_index, (list, tuple))
            if input_transform == "resize_concat":
                self.in_channels = sum(in_channels)
            else:
                self.in_channels = in_channels
        else:
            self.in_channels = in_channels

    def _transform_inputs(self, inputs):
        """Нативная замена mmseg.ops.resize"""
        if self.input_transform == "resize_concat":
            inputs = [inputs[i] for i in self.in_index]
            target_size = inputs[0].shape[2:]
            upsampled_inputs = [
                F.interpolate(x, size=target_size, mode="bilinear", align_corners=self.align_corners) for x in inputs
            ]
            inputs = torch.cat(upsampled_inputs, dim=1)
        elif self.input_transform == "multiple_select":
            inputs = [inputs[i] for i in self.in_index]
        else:
            # Если in_index - список, а трансформации нет, берем первый индекс
            idx = self.in_index if isinstance(self.in_index, int) else self.in_index[0]
            inputs = inputs[idx]
        return inputs

    # @auto_fp16
    @abstractmethod
    def forward(self, inputs):
        pass

    def cls_seg(self, feat):
        if self.dropout is not None:
            feat = self.dropout(feat)
        return self.conv_seg(feat)
