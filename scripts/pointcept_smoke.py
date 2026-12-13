"""CPU smoke test for the Pointcept setup (no GPU needed): imports, config, model build, data loading.

  conda activate pointcept
  export PYTHONNOUSERSITE=1 WANDB_MODE=disabled PYTHONPATH=/path/to/Pointcept:/path/to/tier1_hydro_twin/hpc/stubs
  python scripts/pointcept_smoke.py
"""
import importlib
import os
import sys

ROOT = "/path/to/Pointcept"
CFG = os.path.join(ROOT, "configs/hydro_struct", (sys.argv[1] if len(sys.argv) > 1 else "semseg-pt-v3m1-hydro") + ".py")
os.chdir(ROOT)


def step(t):
    print(f"\n=== {t}", flush=True)


step("1 imports used by tools/train.py")
for mod in ["torch", "spconv.pytorch", "torch_scatter", "torch_cluster", "timm", "peft", "wandb", "pointops",
            "pointcept.models", "pointcept.datasets", "pointcept.engines.defaults", "pointcept.engines.train",
            "pointcept.engines.launch"]:
    try:
        importlib.import_module(mod)
        print(f"ok   {mod}")
    except ModuleNotFoundError as e:
        print(f"MISSING  {mod}  ->  needs module '{e.name}'")
        sys.exit(2)

import torch
from pointcept.utils.config import Config
from pointcept.models import build_model
from pointcept.datasets import build_dataset, point_collate_fn

step("2 config")
cfg = Config.fromfile(CFG)
print("config:", os.path.basename(CFG), "| model:", cfg.model.type, "/", cfg.model.backbone.type, "| classes:", cfg.data.num_classes,
      "| flash:", cfg.model.backbone.get("enable_flash", "n/a"), "| wandb:", cfg.get("enable_wandb", "n/a"))

step("3 build model on CPU (no forward pass: spconv needs the GPU)")
import copy
mcfg = copy.deepcopy(cfg.model)
if not torch.cuda.is_available():          # Pointcept moves class weights to the GPU when the loss is built
    for c in mcfg.get("criteria", []):
        if c.get("weight") is not None:
            print(f"(no GPU here: {c['type']} class weights {list(c['weight'])} are applied in the GPU job)")
            c.pop("weight")
model = build_model(mcfg)
print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M")

step("4 datasets and one transformed sample per split")
for split in ("train", "val"):
    ds = build_dataset(cfg.data[split])
    s = ds[0]
    print(f"{split}: {len(ds)} patches | sample keys {sorted(s.keys())}")
    print(f"   coord {tuple(s['coord'].shape)}  feat {tuple(s['feat'].shape)}  "
          f"segment {tuple(s['segment'].shape)}  labels present {sorted(torch.unique(s['segment']).tolist())}")
batch = point_collate_fn([build_dataset(cfg.data.train)[i] for i in range(2)])
print("collated batch of 2: coord", tuple(batch["coord"].shape), "| offset", batch["offset"].tolist())

step("ALL OK - ready for a GPU job")
