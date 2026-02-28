# model settings
model = dict(
    type="EncoderDecoder",
    backbone=dict(
        type="MLPMixer",
        in_channels=[11, 64, 128, 256],
        img_sizes=[240, 60, 30, 15],
        patch_sizes=[4, 2, 2, 2],
        hidden_sizes=[64, 128, 256, 512],
        hidden_s=512,
        hidden_s_factor=1.0,
        hidden_c=1024,
        num_layers=[3, 4, 6, 3],
        drop_p=0.1,
        act_layer=dict(type="TReLU", r1=1.0, r2=0.01),
    ),
    decode_head=dict(
        type="LightHamHead",
        in_channels=[64, 128, 256, 512],
        in_index=[0, 1, 2, 3],
        channels=512,
        ham_channels=512,
        ham_kwargs=dict(MD_R=16),
        dropout_ratio=0.1,
        num_classes=15,
        norm_cfg=dict(type="GN", num_groups=64, requires_grad=True),
        align_corners=False,
        act_cfg=dict(type="TReLU", r1=1.0, r2=0.01),
    ),  # remove this param for original
)
