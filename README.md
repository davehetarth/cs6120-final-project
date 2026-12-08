# Does Memory Consolidation Break RAG's Four Abilities?

CS 6120 final project, Group 4: Abhimanyu Bhasin, Jingqi Cao, Hetarth Siddharth Dave, Arvind Dharmesh Parekh.

Memory agents often keep a short note instead of the documents they read, and answer later from the note. We test what that does to the four abilities measured by the RGB benchmark. Qwen3 4B and Qwen3 8B write an 80 word note from RGB's five documents without seeing the question, then answer from the note only. We compare this with answering from the original documents, on the same questions and the same documents, on a held out 70% test split.

## Pipeline

1. **Frozen split.** `make_split.py` split RGB's English questions 30% tune and 70% test, seed 6120, into `splits/split_30_70.json`. All choices were made on tune; test was run once at the end. The split is frozen, so do not rerun this script.
2. **Closed book check.** `closed_book.py` asks four models every question with no documents. Output: `results/*_closedbook_*.jsonl` and `results/knew_it.csv`, which marks the questions each model already knew.
3. **Original and note runs.** `ragmem/run_summary.py` builds RGB's five documents for each question, then either answers from them, which is the baseline, or first writes a note and answers from the note. Each run is set by a file in `configs` and launched on the Explorer cluster with `explorer/run.sbatch`. `ragmem/check_run.py` verifies every finished run. Output: `results/MODEL_CONDITION_SPLIT.jsonl`, for example `results/qwen3-4b_len80_test.jsonl`.
4. **Scoring.** `Script_Role_C/paired_test.py` compares the original and note runs on the same questions with paired bootstrap intervals, and `Script_Role_C/build_final_table.py` combines both models. Output: `Script_Role_C/outputs/final/`, including `FINAL_TABLE.csv` and `FINAL_RESULTS.md`.
5. **Retention and other note analyses.** `ragmem/paper_numbers.py` reads the saved test runs and recomputes the paper numbers that come from the notes themselves: how often a note still contains the gold answer, accuracy split by that, how answers were lost, integration parts kept, closed book rates, known versus unknown questions, the planted fact counts in the one pager and the example notes. Output: `results/paper_numbers.txt`.
6. **Hedge analysis.** `hedges.py` and `hedge_survival.py` check whether notes keep uncertainty words such as "reportedly" from the documents. Output: `results/hedge_stats_tune.json`, `results/*_hedges*.jsonl` and `results/ROLE_D_findings.md`.

## Repository map

| Path | What it is |
|---|---|
| `splits/split_30_70.json` | the frozen tune and test split of question ids |
| `DECISIONS.md` | decisions the team froze, such as data files and split rules |
| `make_split.py` | made the split, step 1 |
| `closed_book.py` | closed book check, step 2 |
| `ragmem/` | the original and note pipeline, step 3. `run_summary.py` runs it, `notes.py` writes notes, `check_run.py` verifies a run, `data.py` loads RGB and picks documents, `scoring.py` applies RGB's rule, `models.py` loads the models, `contexts.py` builds the answer prompt, `add_docs.py` added documents to early result files, `paper_numbers.py` recomputes the note analyses, step 5 |
| `prompts/` | the note prompts. `plain.txt` is the 80 word note used in the paper |
| `configs/` | one file per run. The four `final_*_test.yaml` files are the test runs in the paper |
| `explorer/` | cluster scripts: `setup_env.sh` installs everything once, `env.sh` is loaded before each run, `run.sbatch` is the batch job |
| `EXPLORER.md` | step by step instructions for running on Explorer |
| `Script_Role_C/` | scoring and the final tables, step 4. See `Script_Role_C/README.md` |
| `hedges.py`, `hedge_survival.py` | hedge analysis, step 6 |
| `results/` | all model outputs and the closed book table. See `results/README.md` |
| `tests/test_role_a.py` | tests for the pipeline in `ragmem`, no GPU needed |
| `logs/` | batch job logs are written here on the cluster |
| `other.txt` | where the data and models come from |

## Setup

The model runs were done on Northeastern's Explorer cluster. `EXPLORER.md` has the full steps. In short, from the repository root on a GPU node:

    bash explorer/setup_env.sh
    source explorer/env.sh
    python tests/test_role_a.py

The setup script creates a conda environment with Python 3.11, installs PyTorch 2.5.1 built for CUDA 12.1 and `requirements.txt`, and downloads RGB into `third_party/RGB`. The tests should print `19/19 passed`.

RGB is not stored in this repository. To get it on another machine, for example to rescore without a GPU:

    git clone https://github.com/chen700564/RGB third_party/RGB

## Reproducing the paper

### Main table, no GPU needed

All model outputs are in `results`, so the main comparison can be recomputed with plain Python 3.9 or later, from the repository root:

    python Script_Role_C/paired_test.py results/qwen3-4b_original_test.jsonl results/qwen3-4b_len80_test.jsonl --root . --out reproduced/4b
    python Script_Role_C/paired_test.py results/qwen3-8b_original_test.jsonl results/qwen3-8b_len80_test.jsonl --root . --out reproduced/8b
    python Script_Role_C/build_final_table.py reproduced

Compare `reproduced/FINAL_TABLE.csv` with `Script_Role_C/outputs/final/FINAL_TABLE.csv`. Adding `--gold-dir third_party/RGB/data` to `paired_test.py` regrades every answer against RGB's gold answers.

### Note analyses, no GPU needed

Needs RGB in `third_party/RGB/data`. From the repository root:

    python -m ragmem.paper_numbers --out results/paper_numbers.txt

This gives Figure 2, Tables 3, 4, 5 and 7, the integration parts kept, the known versus unknown numbers and the one pager's Table 9. On Explorer, run it on a compute node, since the login node stops it for using too much memory.

### Rerunning the models

Each result file is made by one config. On Explorer, from the repository root:

    sbatch explorer/run.sbatch configs/final_qwen3-4b_original_test.yaml
    sbatch explorer/run.sbatch configs/final_qwen3-4b_len80_test.yaml
    sbatch explorer/run.sbatch configs/final_qwen3-8b_original_test.yaml
    sbatch explorer/run.sbatch configs/final_qwen3-8b_len80_test.yaml

Each log in `logs` should end with `ALL CHECKS PASSED`. `EXPLORER.md` lists which config makes every result file, including the tune runs used to choose the note length and format. Decoding is greedy, so a rerun with the same software and GPU type should give the same or nearly the same answers.

### Closed book check

    python closed_book.py run --model qwen3-4b --rgb-dir third_party/RGB/data
    python closed_book.py run --model qwen3-8b --rgb-dir third_party/RGB/data --load-4bit
    python closed_book.py table --out results/knew_it.csv

The same command with `--model qwen3-1.7b`, or with `--model llama3.1-8b --load-4bit`, gives the other two models. Llama needs an approved Hugging Face account.

### Hedge analysis

    python hedge_survival.py stats
    python hedge_survival.py score results/qwen3-4b_len80_test.jsonl results/qwen3-8b_len80_test.jsonl

## Tests

    python tests/test_role_a.py
    python -m unittest discover -s Script_Role_C -p "test_*.py" -v

The first checks the note pipeline with a small fake dataset and a mock model. The second checks the scoring rules. Neither needs a GPU or the RGB data.

## Settings

Qwen3 4B runs in float16 and Qwen3 8B in 4 bit, both with Qwen3's thinking mode off and greedy decoding. Every model writes its own notes. The note prompt never contains the question, and each result row stores the documents the model read and a hash of the note prompt, so the original and note runs can be checked to use the same documents.
