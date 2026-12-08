#!/bin/bash
# Group 4: Abhimanyu Bhasin, Jingqi Cao, Hetarth Siddharth Dave, Arvind Dharmesh Parekh
# What it does: one time setup on an Explorer GPU node. Creates the conda environment, installs
#   PyTorch 2.5.1 built for CUDA 12.1 and everything in requirements.txt, downloads RGB into
#   third_party/RGB and checks that the GPU works.
# Output: the conda environment in the envs folder in your home directory, and the RGB data
#   in third_party/RGB.
# Pipeline: run once before anything else.
# one-time setup, run it on a GPU node (after srun), from the project folder
ENV=$HOME/envs/rag-roleA
if [ -z "$SLURM_JOB_ID" ]; then
  echo "You're on the login computer ($(hostname)). Get a GPU node first with srun (see EXPLORER.md step 2)."
  exit 1
fi
export PIP_CACHE_DIR=/scratch/$USER/pip_cache CONDA_PKGS_DIRS=/scratch/$USER/conda_pkgs
mkdir -p "$PIP_CACHE_DIR" "$CONDA_PKGS_DIRS"

module load anaconda3/2024.06 || { echo "anaconda3/2024.06 not found: run 'module avail anaconda' and edit explorer/*.sh"; exit 1; }
if [ -d "$ENV" ] && [ ! -x "$ENV/bin/python" ]; then
  echo "== Removing a half-made env from an earlier interrupted install"
  rm -rf "$ENV"
fi
if [ ! -d "$ENV" ]; then
  echo "== Creating conda env at $ENV"
  conda create -y -p "$ENV" python=3.11 || exit 1
fi
source activate "$ENV" || exit 1

echo "== Installing PyTorch and requirements (takes a few minutes the first time)"
pip install -q --upgrade pip
# newest torch needs a newer GPU driver than Explorer has, so use the CUDA 12.1 build
pip install -q "torch==2.5.1" --index-url https://download.pytorch.org/whl/cu121 || exit 1
pip install -q -r requirements.txt -c explorer/constraints.txt || exit 1

if [ ! -f third_party/RGB/data/en.json ]; then
  echo "== Downloading the RGB benchmark"
  git clone -q https://github.com/chen700564/RGB third_party/RGB || exit 1
fi

echo "== Checking"
python - <<'PY' || { echo "== SETUP NOT DONE: PyTorch can't use the GPU (see above). Paste this output to get help."; exit 1; }
import sys, torch, transformers
print("torch", torch.__version__, "| transformers", transformers.__version__)
if not torch.cuda.is_available():
    sys.exit("PyTorch can't see a GPU.")
print("GPU:", torch.cuda.get_device_name(0))
x = torch.ones(1024, 1024, device="cuda", dtype=torch.float16)
print("GPU test calculation:", "ok" if float((x @ x)[0, 0]) == 1024.0 else "WRONG")
PY
ls third_party/RGB/data/en.json third_party/RGB/data/en_int.json third_party/RGB/data/en_fact.json \
   third_party/RGB/config/instruction.yaml && echo "== Setup done"
