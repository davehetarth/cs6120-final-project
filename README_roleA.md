# Role A: summary notes

The model reads RGB's 5 documents and writes a short note (without seeing the question). Then it answers the question using only the note. Everything else (documents, answer prompt, scoring) is the same as the baseline, so the difference between the two is just the summarizing.

## How to run

On Explorer, see `EXPLORER.md` for setup. Every run is two commands:

    python -m ragmem.run_summary --config configs/<config>.yaml
    python -m ragmem.check_run   --config configs/<config>.yaml

`check_run` should end with `ALL CHECKS PASSED`. If a run stops in the middle, run the same command again and it continues.

Tests (no GPU needed): `python tests/test_role_a.py` should print `19/19 passed`.

## Configs

| Config | What it does |
|---|---|
| `0_mock_smoke`, `1_qwen3-4b_smoke` | quick test runs |
| `2_qwen3-4b_len80_tune` | main run: 4B, 80-word notes |
| `2b_qwen3-4b_original_tune`, `2c_qwen3-8b_original_tune` | baselines (answer from the original documents) |
| `3_qwen3-4b_lengths_tune` | 30 / 80 / 150-word notes |
| `4_qwen3-4b_resummary_tune` | summarize the note a second time |
| `5_qwen3-1.7b_len80_tune`, `6_qwen3-8b_len80_tune`, `7_llama3.1-8b_len80_tune` | other models |
| `8_sourcehedge_qwen3-4b_tune` | Arvind's format (one fact per line, max 6 lines) |
| `9_perdoc_qwen3-4b_len80_tune` | one short note per document, joined together |
| `final_*_test` | final runs on the 70% test split (only after the prompts are frozen) |

## Output

- `results/<model>_<condition>_<split>.jsonl`, e.g. `qwen3-4b_len80_tune.jsonl`: one row per question and noise rate with `qid, task, model, condition, note, answer, label`, plus `noise_rate`, `docs` (the 5 documents), `note_words` and the refusal fields from `scoring.py`.
- `results/notes/`: saved notes, so reruns don't regenerate them.

Older result files didn't save `docs`. `python -m ragmem.add_docs <files>` adds them (no rerun needed).

## Files

- `ragmem/notes.py`: writing notes
- `ragmem/run_summary.py`: runs everything
- `ragmem/check_run.py`: checks a finished run
- `ragmem/add_docs.py`: adds documents to old result files
- `ragmem/data.py`, `scoring.py`, `contexts.py`, `models.py`: from the baseline package (small edits in the last two)
- `prompts/`: the note prompts (see `prompts/README.md`)

## Settings we fixed

- Split: Hetarth's `splits/split_30_70.json`
- Data: `en.json` for noise and rejection (DECISIONS.md)
- float16 everywhere, greedy decoding, Qwen3 thinking off
- Each model writes its own notes, and the note writer never sees the question

## Still open

- Freeze the prompts before the final runs
- Arvind's format needs a v2 prompt (the model copied the `<fact>` placeholder literally)
