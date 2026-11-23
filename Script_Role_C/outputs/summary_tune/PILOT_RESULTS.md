# Summary-only pilot: Qwen3-4B and Qwen3-8B

Development data only. Both runs used plain, single-pass notes with an 80-word target and prompt version 8d0fcff2. Each file contains 660 predictions covering 150 distinct dataset/question IDs at multiple noise levels. The same 660 condition/question keys occur in both runs. The 8B run used 4-bit loading; the 4B run did not. Size is not the only difference between the two setups.

| Tune outcome | 4B | 8B |
|---|---:|---:|
| Noise: correct at 0% noise | 77/90 | 74/90 |
| Noise: correct at 80% noise | 41/90 | 47/90 |
| Noise: strict refusals at 0% noise | 10/90 | 5/90 |
| Rejection: strict refusals at 100% noise | 42/90 | 36/90 |
| Integration: correct at 0% noise | 15/30 | 10/30 |
| Integration: correct at 40% noise | 5/30 | 6/30 |
| Counterfactual: detected the error and answered correctly, among closed-book known items | 2/10 | 2/12 |

At 80% noise, 15 paired questions were correct only for 8B and nine only for 4B. The paired accuracy difference was +6.7 percentage points (95% question-bootstrap interval: -4.4 to +16.7). The pilot does not establish a reliable overall model advantage. No comparison against original documents is available.

**Scoring.** Correctness and factual-error detection use the labels supplied in the JSONL. They have not been independently validated against RGB gold answers in this report. Strict refusals were recomputed from the answer text. The updated draft rule recognizes the explicit RGB refusal as a final answer, including after an explanation, and agrees with the pipelines' strict flags on all 1,320 rows. Agreement with another rule is not validation against human judgment. For false refusals we treat the noise and integration conditions as originally answerable; verify the original evidence selection before final reporting.

**Audit before freezing.** There are 53 strict-versus-loose disagreements across the two files. For example, 8B rejection qid 36 says the rover name is missing and supplies no name; qid 287 says the name is missing but proposes Pixel Fold. A broader rule should distinguish these outcomes. Review the answer against the exact question, label the final response as refusal, substantive answer or ambiguous, and document the reason. Also sample strict agreements to check errors both rules could miss. Preserve a completed audit sheet separately: rerunning the pilot regenerates the blank worksheet.

**Files.** summary_rates.csv gives per-model numerators, denominators and Wilson intervals by task, noise level and closed-book stratum. paired_models.csv reports 8B minus 4B on matched IDs with paired bootstrap intervals (2,000 resamples, seed 6120). For the counterfactual paired comparison, only the nine questions both models knew are eligible. refusal_checks.csv and refusal_review.csv document the label comparison. All intervals are descriptive and per condition, not adjusted for multiple comparisons.

**Next.** Independently verify answer labels with en.json, en_int.json and en_fact.json. Obtain the matching original-document predictions and verify the same passages/settings before attributing a change to summarization. Freeze scoring before evaluating the held-out test split.

Reproduce from the team repository root (replace paths with the two JSONL files):

    python role_c/summary_pilot.py path/to/qwen3-4b_len80_tune.jsonl path/to/qwen3-8b_len80_tune.jsonl
