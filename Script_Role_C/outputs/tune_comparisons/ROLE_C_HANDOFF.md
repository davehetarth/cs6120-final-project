# Role C: tuning-set results for the team

These are development results, not the final held-out test results. The first two columns compare accuracy on matched questions at 40% noise. The third counts strict refusals when none of the documents support an answer.

| Model and input | Noise: correct / 90 | Integration: correct / 30 | Rejection: correctly refused / 90 |
|---|---:|---:|---:|
| Qwen3-4B original | 86 | 20 | 27 |
| 4B plain, 30-word target | 62 | 3 | 54 |
| 4B plain, 80-word target | 66 | 5 | 42 |
| 4B plain, 150-word target | 76 | 5 | 40 |
| 4B per-document notes | 59 | 6 | 54 |
| 4B structured, up to six facts | 69 | 6 | Not run in supplied files |
| Qwen3-8B original | 85 | 17 | 20 |
| 8B plain, 80-word target | 70 | 6 | 36 |

At 40% noise, both models answered fewer questions correctly from plain 80-word notes than from original documents. When no document contained the answer, both models correctly refused more often. The per-document approach did not consistently outperform a single note. The structured run covers six settings and does not include rejection or counterfactual questions.

Correctness uses the run-provided labels; strict refusals were recomputed from answer text. See comparisons.csv for all available settings, false refusals, counterfactual detection under different rules, closed-book strata and paired 95% intervals. The reference column identifies the comparator; delta_pp is condition minus reference in percentage points. See coverage.csv for the input files. Freeze the counterfactual scoring rule before evaluating the held-out predictions.
