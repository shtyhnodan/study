from torch import nn


class CombinedLoss(nn.Module):
    def __init__(self, losses, weights):
        super().__init__()
        self.losses = nn.ModuleList(losses)
        self.weights = weights

    def forward(self, pred, target):
        total = 0
        for loss_fn, w in zip(self.losses, self.weights):
            total += w * loss_fn(pred, target)
        return total
