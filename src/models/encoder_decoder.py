from typing import Any, Dict

from torch import Size, Tensor, nn
from torch.nn import functional as F

from src.models import build_model


class EncoderDecoder(nn.Module):
    """Encoder-Decoder model for satellite image segmentation."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        """Initialize the encoder-decoder model.

        Args:
            cfg: Configuration dictionary containing 'backbone' and 'decode_head' keys.
        """
        super(EncoderDecoder, self).__init__()
        self.backbone = build_model(cfg["backbone"])
        self.decode_head = build_model(cfg["decode_head"])

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass through the model.

        Args:
            x: Input tensor of shape (N, C, H, W).

        Returns:
            Output tensor of shape (N, C, H, W) after interpolation.
        """
        output = self.decode_head(self.backbone(x))
        return self.interpolate_output(output, x.shape[2:])

    def interpolate_output(self, data: Tensor, size: Size) -> Tensor:
        """Interpolate output to target size if needed.

        Args:
            data: Input tensor to interpolate.
            size: Target spatial size (H, W).

        Returns:
            Interpolated tensor of shape (N, C, H, W).
        """
        output_size = data.shape[2:]
        if output_size != size:
            return F.interpolate(
                input=data,
                size=size,
                mode="bilinear",
                align_corners=False,
            )
        return data
