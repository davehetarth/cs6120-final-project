# Role C: scoring and results

## Reproduce the final held-out table

Run from the repository root with Python 3.9 or later. Only the standard library is needed. Inputs: four test JSONLs in results/, results/knew_it.csv and splits/split_30_70.json. No GPU or new inference is required.

```sh
python Script_Role_C/paired_test.py results/qwen3-4b_original_test.jsonl results/qwen3-4b_len80_test.jsonl --root . --out reproduced/4b
python Script_Role_C/paired_test.py results/qwen3-8b_original_test.jsonl results/qwen3-8b_len80_test.jsonl --root . --out reproduced/8b
python Script_Role_C/build_final_table.py reproduced
```

Compare reproduced/FINAL_TABLE.csv with [the submitted table](outputs/final/FINAL_TABLE.csv). Read [the results](outputs/final/FINAL_RESULTS.md) for denominators and limitations. Accuracy uses the correctness flags supplied with these runs. Review worksheets are not completed human annotations.

## Earlier development tools (separate from final evaluation)


    python Script_Role_C/score.py inventory

This checks B's question keys against the frozen split for all four models. It writes only tuning-set counts to `Script_Role_C/outputs/tune_inventory.csv`. These counts describe B's closed-book labels, not RAG accuracy. The CSV supplied here was generated using the team's files.

## When document or summary predictions arrive

1. Restore original English RGB files under `third_party/RGB/data/`: en.json (noise and rejection), en_int.json (integration), en_fact.json (counterfactual). Gold labels come from these files, never from the model outputs.
2. Copy `Script_Role_C/runs.example.json` to `Script_Role_C/runs.json`. Example filenames are placeholders, not completed experiments. Register only runs actually available. An original-only manifest works. Paths are relative to the repository root. For a mixed file, add a row selector such as `"select":{"condition":"plain_80","noise_rate":0.4}` to its manifest entry. Verify settings against the run config. For comparison, use the same model, evidence mix, prompts for answering, document selection and question IDs; vary only the note condition. Use distinct settings for different noise ratios or evidence selection. Do not register one unfiltered file as two conditions. Condition `original` denotes the baseline. A summary condition can be named `plain_80`, etc.
3. Accepted rows: team format `qid,answer` (answer is the prediction) or RGB output format `id,prediction`. Optional row model/task must agree with the manifest. No labels from these files are used. Preserve raw model answers. An empty response is a run error to inspect, not an automatic refusal.
4. Develop on tune and check ambiguous answers manually. For a small pilot add `--partial`. When the rules are frozen, run test once for the paper:

        python Script_Role_C/score.py score Script_Role_C/runs.json --split tune
        python Script_Role_C/score.py score Script_Role_C/runs.json --split test

Each run of the command rebuilds the split report from its manifest; keep *all* desired entries in the manifest. Outputs go to `Script_Role_C/outputs/tune/`, `tune_pilot/`, or `test/`. Only the selected split's predictions are scored. Non-pilot runs require complete coverage for each registered condition. Inspect the run log before making any claim about model/ability coverage; a manifest covering only noise cannot answer questions about all four abilities.

## Metrics and draft decisions

- **Noise robustness & information integration:** RGB's case-insensitive *substring* match. Every required part must occur; any alias within a nested group may match. An explicit refusal is not correct. This is not whole-string equality. Audit short strings, alternative date formats and text that mentions an answer only to deny it.
- **Negative rejection:** refusals / all originally unanswerable prompts. Noise and rejection can use the same IDs with different original evidence; do not merge them.
- **False-refusal rate:** refusals / all prompts whose *original supplied evidence* supports the gold answer, including summaries that dropped it. A wrong substantive answer is not a refusal. Reported per ability/setting; do not average percentages across different denominators. For fact runs, specify `answerable_in_original` from the original evidence (or per row for mixed evidence); knowing a fact closed-book does not make its documents answerable.
- **Counterfactual robustness:** include only questions the same model got right closed-book. Report explicit error detection, correct gold answer with detection (both over eligible questions), and correction conditional on detection (separate denominator). Detection uses the literal English signal “factual error(s)”, not general semantic judging. Audit negated mentions and synonyms. With no detections the conditional rate is undefined, not zero. Do not compare conditional correction using a paired delta because the two sets of detected questions may differ.
- **Refusal vocabulary: proposed, not team-approved.** See `PHRASES` in score.py. Accepts complete, case-normalized phrases or the terminal RGB refusal after an explanation, to avoid scoring “I don't know, but it was Paris” as an unqualified refusal. Variant or mixed answers can be missed. `review_mixed_refusal` flags responses containing a known phrase with other text; also sample unflagged responses on tune. Review before freezing and record agreed choices in the root DECISIONS.md. Rerun tune after changes. Do not select rules on test.
- **Uncertainty:** rates have 95% Wilson intervals and explicit denominators. For a summary and corresponding original run, changes use the same question IDs, summary minus original, with a paired question bootstrap (2,000 resamples, seed 6120). Values are fractions; multiply by 100 for percentage points. For tiny groups inspect counts; bootstrap intervals may collapse. Zero denominators have blank rates/intervals.
- **Files:** run_log.csv records input, settings and coverage; questions.csv is the audit trail; rates.csv gives raw counts/rates; paired_changes.csv contrasts each summary with its matched original, including strata `all`, `knew`, and `didnt_know` where defined. Closed-book files alone cannot produce these comparisons.

Source: [RGB evaluator](https://github.com/chen700564/RGB/blob/master/evalue.py). Refusal vocabulary, false refusals, split handling and uncertainty estimates are team-project additions.

## Verification

    python -m unittest discover -s Script_Role_C -p "test_*.py" -v

Tests create temporary synthetic records. They are never included in experiment results.

## Summary-only pilot

See [Pilot results and reproduction steps](outputs/summary_tune/PILOT_RESULTS.md) for the Qwen3-4B/8B tune comparison and refusal audit.
