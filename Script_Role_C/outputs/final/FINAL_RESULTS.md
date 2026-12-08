# Held-out results: original passages vs. an 80-word memory note

Both models lost accuracy at every tested noise level in the noise and integration tasks. Notes increased appropriate refusals when all passages were irrelevant, but also increased false refusals on answerable questions. Counterfactual effects were small in counts, with paired intervals spanning zero for both models.

Each cell gives original and note counts over the same denominator, then the note-minus-original change in percentage points and its 95% paired interval.

| Outcome | Qwen3-4B | Qwen3-8B |
|---|---:|---:|
| Noise accuracy, 40% noise | 200/210 to 174/210; -12.4 [-17.6, -7.6] | 194/210 to 177/210; -8.1 [-13.3, -2.9] |
| Noise accuracy, 80% noise | 171/210 to 109/210; -29.5 [-36.2, -22.9] | 166/210 to 112/210; -25.7 [-32.4, -18.6] |
| False refusals, 80% noise | 3/210 to 42/210; +18.6 [+13.3, +24.3] | 5/210 to 39/210; +16.2 [+11.0, +21.4] |
| Integration accuracy, 40% noise | 44/70 to 20/70; -34.3 [-45.7, -22.9] | 37/70 to 24/70; -18.6 [-30.0, -5.7] |
| Integration false refusals, 40% noise | 6/70 to 31/70; +35.7 [+24.3, +47.1] | 5/70 to 21/70; +22.9 [+12.9, +32.9] |
| Correct refusals, no supporting passages | 47/210 to 102/210; +26.2 [+19.0, +33.3] | 48/210 to 86/210; +18.1 [+11.9, +24.8] |
| Detected an error, closed-book known | 10/24 to 8/24; -8.3 [-29.2, +12.5] | 1/28 to 3/28; +7.1 [-7.1, +21.4] |
| Detected and corrected, closed-book known | 7/24 to 6/24; -4.2 [-16.7, +8.3] | 1/28 to 3/28; +7.1 [-7.1, +21.4] |

At 80% noise, accuracy also fell within both closed-book strata. For 4B it fell from 32/36 to 25/36 on known questions and from 139/174 to 84/174 on the remainder. For 8B the respective counts were 31/36 to 24/36 and 135/174 to 88/174. A closed-book success is an observed response, not proof of training-data exposure.

Counterfactual sensitivity: the Role C text rule recognizes the singular and plural forms of factual error regardless of case. With the upstream detection flag instead, detection was 8/24 to 6/24 for 4B and 1/28 to 3/28 for 8B. A marker alone does not establish a correct answer.

Accuracy uses the supplied RGB-style correctness labels, checked against their per-part flags but not independently regraded against raw gold answers. Strict refusal is recomputed from the response text; qualified or partial answers need not count as full refusals. Correct refusal uses originally unanswerable cases; false refusal uses originally answerable cases even if the note dropped supporting evidence. Refusal review sheets are automated flags, not completed human adjudications.

Coverage: 350 unique dataset/question IDs, 10 task/noise settings, 1,540 matched pairs per model. Stored passage text and hashes match within each pair. Do not treat repeated settings as independent questions. Intervals are per setting, not adjusted for multiple comparisons. Development-only formats and lengths are excluded.

Files: FINAL_TABLE.csv contains all unstratified paired differences; each model folder includes the known/unknown strata, numerators, Wilson intervals, paired bootstrap intervals, per-question flags and input hashes. Conditional correction uses the number of detections in each condition; see rates.csv. The audit worksheets carry no human labels.

Reproduction instructions: see [Role C scoring](../../README.md).
