"""
Pointcept config: SpUNet baseline (same data, labels, loss and epochs as the PTv3 config).

Copy to  Pointcept/configs/hydro_struct/semseg-spunet-v1m1-hydro.py
Data root must contain train/ val/ test/ folders written by hydrotwin.data.make_patches.

IMPORTANT: this is written against the Pointcept PTv3 semseg configs (e.g. configs/s3dis/
semseg-pt-v3m1-0-base.py). Before the first run, diff it against the same file in YOUR
Pointcept checkout and copy over any key names that changed between versions.
"""
_base_ = ["../_base_/default_runtime.py"]

# ---- run settings
batch_size = 4           # same as PTv3 for a fair comparison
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

# ---- model: SpUNet (sparse 3D U-Net, MinkUNet-style) - the standard strong CNN baseline
model = dict(
    type="DefaultSegmentor",
    backbone=dict(
        type="SpUNet-v1m1",
        in_channels=4,                      # x, y, z, intensity
        num_classes=NUM_CLASSES,
        channels=(32, 64, 128, 256, 256, 128, 96, 96),
        layers=(2, 3, 4, 6, 2, 2, 2, 2),
    ),
    criteria=[
        dict(type="CrossEntropyLoss", loss_weight=1.0, ignore_index=-1,
             weight=[0.07, 3.02, 10.00, 10.00, 0.90, 1.00, 0.00, 0.34]),   # same class weights as PTv3
        dict(type="LovaszLoss", mode="multiclass", loss_weight=1.0, ignore_index=-1),
    ],
)

# ---- schedule
epoch = 100
optimizer = dict(type="SGD", lr=0.05, momentum=0.9, weight_decay=0.0001, nesterov=True)
scheduler = dict(type="OneCycleLR", max_lr=optimizer["lr"], pct_start=0.05,
                 anneal_strategy="cos", div_factor=10.0, final_div_factor=10000.0)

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
