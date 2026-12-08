This doc was mainly for the team and to save time I used AI to make these steps 

# Running on Explorer

Steps to run on Northeastern's Explorer cluster. Every result file in `results` was made this way.

First steps only for team for when they locally experiment

## 1. Get the code onto Explorer

Log in to Open OnDemand at https://ood.explorer.northeastern.edu, go to home and upload a zip of the repo on the Files page and unzip it in your home folder.

## 2. One time setup

Do not install on the login node, it gets stopped. Get a GPU node first, then run the setup script from the project folder:

    srun --partition=gpu-interactive --nodes=1 --gres=gpu:1 --cpus-per-task=4 --mem=32G --time=02:00:00 --pty /bin/bash
    cd cs6120-final-project-main
    bash explorer/setup_env.sh

## 3. Check it works

Still on the GPU node:

    source explorer/env.sh
    python tests/test_role_a.py
    python -m ragmem.run_summary --config configs/1_qwen3-4b_smoke.yaml
    python -m ragmem.check_run --config configs/1_qwen3-4b_smoke.yaml --samples 3

The tests should print `19/19 passed` and the check should end with `ALL CHECKS PASSED`. 

## 4. Real runs as batch jobs

Batch jobs keep running after you log out, with an 8 hour limit on the gpu partition. From the project folder on the login node:

    sbatch explorer/run.sbatch configs/final_qwen3-4b_original_test.yaml
    squeue -u $USER
    tail -n 40 logs/roleA_JOBID.out

In `squeue`, PD means waiting and R means running; a finished job disappears from the list. Every log should end with `ALL CHECKS PASSED`. If a job hits the time limit, submit the same line again and it continues where it stopped. Different configs write different files, so they can run at the same time. Logs go to the `logs` folder, which is in the repo as `logs/.gitkeep`.

