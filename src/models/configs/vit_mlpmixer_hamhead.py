# model settings
model = dict(
    type="EncoderDecoder",
    backbone=dict(
        type="VITMLPMixer",
        in_channels=[11, 32, 64, 128],
        img_sizes=[240, 60, 30, 15],
        patch_sizes=[4, 2, 2, 2],
        hidden_sizes=[32, 64, 128, 256],
        num_heads=1,
        use_attention_key=True,
        use_attention_value=True,
        use_attentions=[True, True, True, True],
        hidden_s=64,
        hidden_s_factor=1.0,
        hidden_c=128,
        num_layers=[3, 3, 5, 2],
        drop_p=0.1,
        act_layer=dict(type="GELU"),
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
        act_cfg=dict(type="GELU"),
    ),  # remove this param for original
)
