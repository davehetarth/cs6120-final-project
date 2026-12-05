#!/bin/bash
# run "source explorer/env.sh" before anything else
# model downloads go to /scratch, everything else stays in home
module load anaconda3/2024.06
source activate "$HOME/envs/rag-roleA"
export HF_HOME=/scratch/$USER/hf_cache
export PIP_CACHE_DIR=/scratch/$USER/pip_cache
export CONDA_PKGS_DIRS=/scratch/$USER/conda_pkgs
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
mkdir -p "$HF_HOME" "$PIP_CACHE_DIR" "$CONDA_PKGS_DIRS"
