#!/bin/bash
# Group 4: Abhimanyu Bhasin, Jingqi Cao, Hetarth Siddharth Dave, Arvind Dharmesh Parekh
# What it does: Slurm batch job. Runs run_summary.py for one config, then check_run.py.
# Output: the result files described in run_summary.py, and a log in the logs folder named
#   after the job number that ends with ALL CHECKS PASSED.
# Pipeline: how every tune and test run in the paper was launched.
#SBATCH --job-name=roleA
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out
## Uncomment to get an email when the job ends or fails:
##SBATCH --mail-type=END,FAIL
##SBATCH --mail-user=your.name@northeastern.edu

# usage: sbatch explorer/run.sbatch configs/<config>.yaml
# if it times out just submit it again, it continues where it stopped
CONFIG=${1:?usage: sbatch explorer/run.sbatch configs/<config>.yaml}
cd "$SLURM_SUBMIT_DIR" || exit 1
source explorer/env.sh
echo "Job $SLURM_JOB_ID on $(hostname) | config $CONFIG"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -m ragmem.run_summary --config "$CONFIG" && \
python -m ragmem.check_run   --config "$CONFIG" --samples 2
