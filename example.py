import torch

from models.backbones.asmlp_mixer import AxialShift

if __name__ == "__main__":
    obj = AxialShift(in_channels=1, groups=1, v_shift_sizes=[0], h_shift_sizes=[1], dilation=1)
    print(obj.group_size)
    image = torch.arange(18).resize(2, 1, 3, 3).type(torch.FloatTensor)
    print(obj(image))
    obj = AxialShift(
        in_channels=11,
        groups=9,
        h_shift_sizes=[1, -1, 0, 0, 1, 1, -1, -1, 0],
        v_shift_sizes=[0, 0, 1, -1, 1, -1, 1, -1, 0],
        dilation=1,
    )
    image = torch.arange(198).resize(2, 11, 3, 3).type(torch.FloatTensor)
    obj.forward(image)
