# model settings
model = dict(
    type="EncoderDecoder",
    backbone=dict(
        type="ASMLPMixer",
        in_channels=[11, 32, 64, 128],
        img_sizes=[240, 60, 30, 15],
        patch_sizes=[4, 2, 2, 2],
        hidden_sizes=[32, 64, 128, 256],
        hidden_c=1024,
        num_layers=[6, 4, 4, 3],
        drop_p=0.1,
        groups=8,
        h_shift_sizes=[1, -1, 0, 0, 1, -1, -1, 1],
        v_shift_sizes=[0, 0, 1, -1, 1, -1, 1, -1],
        list_dilations=[
            [1, 1, 2, 2, 3, 3], # for 6 layers
            [1, 1, 2, 2], # for 4 layers
            [1, 2, 2, 3], # for 4 layers
            [1, 2, 2, 3] # for 3 layers
        ],
        use_local_conv=True,
        act_layer=dict(type="TReLU", r1=1.0, r2=0.01),
    ),
    decode_head=dict(
        type="LightHamHead",
        in_channels=[32, 64, 128, 256],
        in_index=[0, 1, 2, 3],
        channels=512,
        ham_channels=512,
        ham_kwargs=dict(MD_R=16),
        dropout_ratio=0.1,
        num_classes=15,
        norm_cfg=dict(type="GN", num_groups=64, requires_grad=True),
        align_corners=False,
        act_cfg=dict(type="TReLU", r1=1.0, r2=0.01),
    ),
)
