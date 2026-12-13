#!/bin/bash
# Creates the 'pointcept' conda env for PTv3 training, matching the PyTorch build that already
# works on the KAU A100 nodes (fairmeta_env: torch 2.6.0 + CUDA 11.8), and fetches Pointcept.
# Run ONCE on the login node (needs internet):  nohup bash scripts/setup_pointcept.sh > logs/setup_pointcept.log 2>&1 &
set -eo pipefail
exec 9>/path/to/tier1_hydro_twin/logs/.setup_pointcept.lock
flock -n 9 || { echo "already running"; exit 1; }
source /app/utils/anaconda3-2024.02/etc/profile.d/conda.sh
export PYTHONNOUSERSITE=1   # never use or count packages from ~/.local
step() { echo; echo "=== $(date +%H:%M) $*"; }

if [ ! -d /path/to/home/.conda/envs/pointcept ]; then
  step "1/6 create env (python 3.11)"
  conda create -n pointcept -y --override-channels -c conda-forge python=3.11 pip
fi
conda activate pointcept
# CentOS 7 has glibc 2.17: the newest numpy/scipy on PyPI only ship wheels for glibc >= 2.28 and then
# pip tries to COMPILE them (fails). So: numpy/scipy from conda-forge (built for glibc 2.17), keep
# numpy below 2.3 for every pip install, and let pip prefer older versions that have ready wheels.
printf "numpy<2.3\ntorch==2.6.0\ntorchvision==0.21.0\n" > /tmp/pointcept_constraints_$USER.txt
PIP="pip install --no-cache-dir --prefer-binary -c /tmp/pointcept_constraints_$USER.txt"
step "2/6 numpy + scipy from conda-forge, then torch 2.6.0 + CUDA 11.8 (same as fairmeta_env)"
conda install -n pointcept -y --override-channels -c conda-forge "numpy<2.3" scipy h5py pyyaml
$PIP torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu118
step "3/6 torch-scatter + spconv (pre-built wheels for torch 2.6 / cu118)"
$PIP torch-scatter torch-cluster torch-sparse -f https://data.pyg.org/whl/torch-2.6.0+cu118.html
$PIP spconv-cu118
step "4/6 other Pointcept requirements"
$PIP timm addict einops plyfile termcolor tensorboard tensorboardx yapf ninja torch-geometric peft wandb
# safety: make sure nothing above replaced the CUDA 11.8 torch/torchvision pair
$PIP --force-reinstall --no-deps torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu118
step "5/6 Pointcept source"
if [ ! -d /path/to/Pointcept ]; then
  git clone --depth 1 https://github.com/Pointcept/Pointcept.git /path/to/Pointcept
fi
mkdir -p /path/to/Pointcept/configs/hydro_struct
cp /path/to/tier1_hydro_twin/src/hydrotwin/seg/semseg-pt-v3m1-hydro.py /path/to/Pointcept/configs/hydro_struct/
# load only PTv3 + SpUNet (the other Pointcept models need libraries that cannot be built on CentOS 7)
cd /path/to/Pointcept
cp -n pointcept/models/__init__.py pointcept/models/__init__.py.orig
python - <<'PY'
import re
p = "pointcept/models/__init__.py"
keep = {"builder", "default", "modules", "sparse_unet", "point_transformer_v3"}
out = [("# (off on KAU HPC) " + l) if (m := re.match(r"\s*from \.(\w+) import", l)) and m.group(1) not in keep else l
       for l in open(p + ".orig")]
open(p, "w").write("".join(out))
PY
cp -n pointcept/datasets/__init__.py pointcept/datasets/__init__.py.orig
python /path/to/tier1_hydro_twin/hpc/slim_pointcept_datasets.py > /dev/null   # only DefaultDataset (others need open3d etc.)
step "6/6 CPU smoke test (imports, config, model build, data loading)"
export WANDB_MODE=disabled PYTHONPATH=/path/to/Pointcept:/path/to/tier1_hydro_twin/hpc/stubs
python /path/to/tier1_hydro_twin/scripts/pointcept_smoke.py
step "ALL DONE"
