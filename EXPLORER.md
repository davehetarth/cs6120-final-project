# Running on Explorer

## 1. Get the code onto Explorer
Open OnDemand (https://ood.explorer.northeastern.edu

## 2. Check it works, use thwse commands

    source explorer/env.sh
    python tests/test_role_a.py                                   
    python -m ragmem.run_summary --config configs/1_qwen3-4b_smoke.yaml
    python -m ragmem.check_run   --config configs/1_qwen3-4b_smoke.yaml

## 4. Real runs (batch jobs)
These keep running after you close the browser (8 hour limit on the gpu partition):

    sbatch explorer/run.sbatch configs/2_qwen3-4b_len80_tune.yaml
    squeue -u $USER                       # PD = waiting, R = running, gone = finished
    tail -n 40 logs/roleA_<jobid>.out     # should end with ALL CHECKS PASSED

If a job hits the time limit, submit it again and it continues. Different configs write different
files so they can run at the same time.

