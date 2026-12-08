# Results

## Closed-book check (Role B)
- `*_closedbook_*.jsonl`: one row per question, answers given with NO documents.
- `knew_it.csv`: columns task, qid, model, knew (1 = correct by RGB exact match).

Usable wrong-fact questions (known + in test split):
Llama 3.1 8B: 47 · Qwen3-8B: 28 · Qwen3-4B: 24 · Qwen3-1.7B: 11

## Role A runs: original documents vs notes
Made by `ragmem/run_summary.py`, see `EXPLORER.md` for how to run them. File names are model, condition and split, for example `qwen3-4b_len80_test.jsonl`. One row per question and noise rate.

Test split, the runs behind the paper, 1540 rows each:
`qwen3-4b_original_test.jsonl`, `qwen3-4b_len80_test.jsonl`, `qwen3-8b_original_test.jsonl`, `qwen3-8b_len80_test.jsonl`

Tune split, used to choose the note setting, 660 rows each except the source and hedge run:
`qwen3-4b_original_tune.jsonl`, `qwen3-4b_len30_tune.jsonl`, `qwen3-4b_len80_tune.jsonl`, `qwen3-4b_len150_tune.jsonl`, `qwen3-4b_per_doc-len80_tune.jsonl`, `qwen3-4b_source_hedge_note_v1-f6_tune.jsonl`, `qwen3-8b_original_tune.jsonl`, `qwen3-8b_len80_tune.jsonl`

Main columns: `task`, `qid`, `noise_rate`, `condition`, which is `original` or a note setting such as `len80`, `docs` and `docs_hash` for the exact documents the model read, `note` and `note_words`, `answer`, `label` for correct by RGB's rule, and `refused` for RGB's refusal sentence. `prompt_version` is a hash of the note prompt that was used.
