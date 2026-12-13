"""
Pointcept config: Point Transformer V3 for hydraulic-structure segmentation of airborne LiDAR.

Copy to  Pointcept/configs/hydro_struct/semseg-pt-v3m1-hydro.py
Data root must contain train/ val/ test/ folders written by hydrotwin.data.make_patches.

IMPORTANT: this is written against the Pointcept PTv3 semseg configs (e.g. configs/s3dis/
semseg-pt-v3m1-0-base.py). Before the first run, diff it against the same file in YOUR
Pointcept checkout and copy over any key names that changed between versions.
"""
_base_ = ["../_base_/default_runtime.py"]

# ---- run settings
batch_size = 4           # total; 4 x 60k points fits an A100-40GB without flash-attn
num_worker = 16
mix_prob = 0.8
empty_cache = False
enable_amp = True
enable_wandb = False   # compute nodes have no internet; logs go to TensorBoard instead

CLASSES = ["ground", "water_channel", "bridge_deck", "culvert_opening",
           "embankment", "building", "vegetation", "other"]
NUM_CLASSES = len(CLASSES)
DATA_ROOT = "/path/to/data/tier1_hydro_twin/pointcept/hydro_struct"
GRID = 0.10              # 10 cm voxels: small culvert openings need fine resolution

# ---- model
model = dict(
    type="DefaultSegmentorV2",
    num_classes=NUM_CLASSES,
    backbone_out_channels=64,
    backbone=dict(
        type="PT-v3m1",
        in_channels=4,                      # xyz + strength
        order=("z", "z-trans", "hilbert", "hilbert-trans"),
        stride=(2, 2, 2, 2),
        enc_depths=(2, 2, 2, 6, 2),
        enc_channels=(32, 64, 128, 256, 512),
        enc_num_head=(2, 4, 8, 16, 32),
        enc_patch_size=(128, 128, 128, 128, 128),     # 128 without flash-attn (Pointcept advice)
        dec_depths=(2, 2, 2, 2),
        dec_channels=(64, 64, 128, 256),
        dec_num_head=(4, 4, 8, 16),
        dec_patch_size=(128, 128, 128, 128),
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.3,
        shuffle_orders=True,
        pre_norm=True,
        enable_rpe=False,
        enable_flash=False,                 # flash-attn cannot be built on CentOS 7 / glibc 2.17
        upcast_attention=True,
        upcast_softmax=True,
        enc_mode=False,         # was cls_mode in older Pointcept versions
        pdnorm_bn=False,
        pdnorm_ln=False,
        pdnorm_decouple=True,
        pdnorm_adaptive=False,
        pdnorm_affine=True,
        pdnorm_conditions=("ScanNet", "S3DIS", "Structured3D"),
    ),
    criteria=[
        # culverts/bridges are rare: class weights are set after counting labels (see README)
        dict(type="CrossEntropyLoss", loss_weight=1.0, ignore_index=-1,
             weight=[0.07, 3.02, 10.00, 10.00, 0.90, 1.00, 0.00, 0.34]),   # median-frequency, train split, capped at 10
        dict(type="LovaszLoss", mode="multiclass", loss_weight=1.0, ignore_index=-1),
    ],
)

# ---- schedule
epoch = 100
optimizer = dict(type="AdamW", lr=0.006, weight_decay=0.05)
scheduler = dict(type="OneCycleLR", max_lr=[0.006, 0.0006], pct_start=0.05,
                 anneal_strategy="cos", div_factor=10.0, final_div_factor=1000.0)
param_dicts = [dict(keyword="block", lr=0.0006)]

# ---- data
data = dict(
    num_classes=NUM_CLASSES,
    ignore_index=-1,
    names=CLASSES,
    train=dict(
        type="DefaultDataset",
        split="train",
        data_root=DATA_ROOT,
        transform=[
            dict(type="CenterShift", apply_z=True),
            dict(type="RandomRotate", angle=[-1, 1], axis="z", center=[0, 0, 0], p=0.5),
            dict(type="RandomScale", scale=[0.95, 1.05]),
            dict(type="RandomFlip", p=0.5),
            dict(type="RandomJitter", sigma=0.005, clip=0.02),
            dict(type="GridSample", grid_size=GRID, hash_type="fnv", mode="train", return_grid_coord=True),
            dict(type="SphereCrop", point_max=60000, mode="random"),   # 120k ran out of memory on A100-40GB
            dict(type="CenterShift", apply_z=False),
            dict(type="ToTensor"),
            dict(type="Collect", keys=("coord", "grid_coord", "segment"), feat_keys=("coord", "strength")),
        ],
        test_mode=False,
    ),
    val=dict(
        type="DefaultDataset",
        split="val",
        data_root=DATA_ROOT,
        transform=[
            dict(type="CenterShift", apply_z=True),
            dict(type="GridSample", grid_size=GRID, hash_type="fnv", mode="train", return_grid_coord=True),
            dict(type="SphereCrop", point_max=150000, mode="center"),   # val: centre of the patch (the crossing)
            dict(type="CenterShift", apply_z=False),
            dict(type="ToTensor"),
            dict(type="Collect", keys=("coord", "grid_coord", "segment"), feat_keys=("coord", "strength")),
        ],
        test_mode=False,
    ),
    test=dict(
        type="DefaultDataset",
        split="test",
        data_root=DATA_ROOT,
        transform=[
            dict(type="CenterShift", apply_z=True),
        ],
        test_mode=True,
        test_cfg=dict(
            voxelize=dict(type="GridSample", grid_size=GRID, hash_type="fnv", mode="test",
                          return_grid_coord=True),
            crop=None,
            post_transform=[
                dict(type="CenterShift", apply_z=False),
                dict(type="ToTensor"),
                dict(type="Collect", keys=("coord", "grid_coord", "index"), feat_keys=("coord", "strength")),
            ],
            aug_transform=[[dict(type="RandomScale", scale=[1, 1])]],
        ),
    ),
)
