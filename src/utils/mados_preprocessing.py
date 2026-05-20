import torch
import torch.nn.functional as f


def create_border(target: torch.Tensor, thickness: int = 6, background: int = 0) -> torch.Tensor:
    binary_mask = (target != background).float().unsqueeze(1)

    k = 2 * thickness + 1
    y, x = torch.meshgrid(
        torch.arange(k, dtype=torch.float32) - thickness,
        torch.arange(k, dtype=torch.float32) - thickness,
        indexing="ij",
    )
    kernel = ((x**2 + y**2) <= thickness**2).float()
    kernel = kernel.view(1, 1, k, k).to(target.device)
    dilated_mask = f.conv2d(binary_mask, kernel, padding=thickness)
    dilated_mask = (dilated_mask > 0).float()
    return (binary_mask - dilated_mask).squeeze(dim=1)


def add_random_background_pixels(target: torch.Tensor, border: torch.Tensor, ratio: float = 0.01, background: int = 0):
    result = border.clone()
    for b in range(target.shape[0]):
        n_object = (target[b] != background).sum().item()
        n_random = int(n_object * ratio)
        candidates = ((target[b] == background) & (border[b] == 0)).nonzero(as_tuple=False)
        n_candidates = candidates.shape[0]
        if n_candidates == 0 or n_random == 0:
            continue
        n_random = min(n_random, n_candidates)
        chosen = candidates[torch.randperm(n_candidates, device=target.device)[:n_random]]
        result[b, chosen[:, 0], chosen[:, 1]] = 1.0

    return result.bool()
