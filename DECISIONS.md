# Project decisions (frozen unless the team agrees to change)

## Data and split
- Noise and rejection tests use `en.json` (original data from the RGB paper), not `en_refine.json`.
- Integration: `en_int.json`. Counterfactual: `en_fact.json`.
- Split: `splits/split_30_70.json`, seed 6120, made per task (300 → 90/210, 100 → 30/70, 100 → 30/70).
- Tune ONLY on "tune". Report ONLY on "test". **Never regenerate the split file.**

## Closed-book check (Role B)
- Prompt: "Answer the following question in a short phrase. Question: {query} Answer:"
- Greedy decoding, max 48 new tokens, Qwen3 thinking mode off.
- 8B models loaded in 4-bit on a Colab T4.
- "Knew it" = closed-book answer correct by RGB's exact-match check.
- Output: `results/knew_it.csv` (columns: task, qid, model, knew).

## Access
- Llama 3.1 is gated: anyone running it needs their own Hugging Face approval.
