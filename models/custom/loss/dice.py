import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6, ignore_index=-1):
        super().__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, pred, target):
        """
        pred: (N, C, H, W) - логиты
        target: (N, H, W) - индексы классов
        """
        # 1. Применяем Softmax (для многоклассовой сегментации)
        pred = F.softmax(pred, dim=1)
        C = pred.size(1)

        # 2. Создаем маску игнорируемых пикселей
        # Это важно: исключаем их из расчета, чтобы не портить статистику
        mask = (target != self.ignore_index).float()

        # 3. Готовим target: заменяем ignore_index на 0, чтобы one_hot не упал,
        # а потом все равно отфильтруем маской.
        target_effective = target.clone()
        target_effective[target == self.ignore_index] = 0
        target_one_hot = F.one_hot(target_effective, num_classes=C).permute(0, 3, 1, 2).float()

        # 4. Применяем маску ко всем каналам
        mask = mask.unsqueeze(1)  # (N, 1, H, W)
        pred = pred * mask
        target_one_hot = target_one_hot * mask

        # 5. Схлопываем пространственные измерения
        dims = (0, 2, 3)  # Считаем по всему батчу и пространству для каждого канала отдельно
        intersection = torch.sum(pred * target_one_hot, dim=dims)
        cardinality = torch.sum(pred + target_one_hot, dim=dims)

        dice_score = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)

        # Возвращаем среднее по всем классам
        return 1 - dice_score.mean()
