# Running on Explorer

## 1. Get the code onto Explorer
Easiest way is through Open OnDemand (https://ood.explorer.northeastern.edu):
Files -> Home Directory -> Upload the zip, then "Open in Terminal" and unzip it:

    unzip -q roleA.zip && mv roleA cs6120-roleA && cd cs6120-roleA

(You can also use ssh with the key from OOD, see the RC "SSH Instructions for Explorer" page.)

## 2. Setup (only once)
Don't install on the login node, it gets killed. Get a GPU node first:

    srun --partition=gpu-interactive --nodes=1 --gres=gpu:1 --cpus-per-task=4 --mem=32G --time=02:00:00 --pty /bin/bash
    cd ~/cs6120-roleA
    bash explorer/setup_env.sh

It should end with a `GPU:` line and `== Setup done`. Note: the newest PyTorch doesn't work with
Explorer's GPU driver (CUDA 12.3), so the script installs torch 2.5.1 (CUDA 12.1 build) and transformers 4.x.

## 3. Check it works

    source explorer/env.sh
    python tests/test_role_a.py                                   # 19/19 passed
    python -m ragmem.run_summary --config configs/1_qwen3-4b_smoke.yaml
    python -m ragmem.check_run   --config configs/1_qwen3-4b_smoke.yaml --samples 3

## 4. Real runs (batch jobs)
These keep running after you close the browser (8 hour limit on the gpu partition):

    sbatch explorer/run.sbatch configs/2_qwen3-4b_len80_tune.yaml
    squeue -u $USER                       # PD = waiting, R = running, gone = finished
    tail -n 40 logs/roleA_<jobid>.out     # should end with ALL CHECKS PASSED

If a job hits the time limit, submit it again and it continues. Different configs write different
files so they can run at the same time.

## Notes
- Model downloads go to /scratch (it gets cleaned every month, but they just download again).
  Code, env and results stay in home.
- Everything runs in float16 so results from different GPUs (V100, A100) match.
- Llama is gated: run `hf auth login` once with an approved Hugging Face account.
