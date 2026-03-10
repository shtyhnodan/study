from models.custom.loss import build_combined_loss

combined_loss=[
  {
    "type": "CrossEntropyLoss",
    "weight": {
      "type": "Tensor",
      "value": [30.4733, 31.3520, 30.4733, 32.3243, 26.9870,  5.1454,  3.1206,  4.7128,
        33.1559,  7.2959,  8.6952, 23.7037, 26.0265, 31.9836, 25.7302],
    },
    "ignore_index": -1,
    "reduction": "mean",
  },
  {
    "type": "DiceLoss",
    "smooth": 1e-6,
    "ignore_index": -1
  }
]
combined_loss_weights={"CrossEntropyLoss": 0.5, "DiceLoss": 0.5}

build_combined_loss(combined_loss, combined_loss_weights)