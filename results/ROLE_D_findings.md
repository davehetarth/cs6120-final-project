# Role D: first hedge-survival results (tune split, Nov 22)

Input: Role A's `qwen3-4b_len80_tune.jsonl` and `qwen3-8b_len80_tune.jsonl`
(plain ~80-word notes, all noise rates). Command:

    python hedge_survival.py score runs/qwen3-4b_len80_tune.jsonl runs/qwen3-8b_len80_tune.jsonl --docs-from-pool [--min-share 0|0.5]

Caveat: the rows have no `docs` field, so the document side is every on-topic
RGB document for the question (~9), not the 5 the model saw. Role A will add
`docs` to future runs.

## Finding 1: RGB answers are almost never uncertain in the documents

| Rule for "the documents hedge the answer" | Questions judged (noise 0, 150 tune Qs) | Kept by notes |
|---|---|---|
| Any hedge within 10 words of any mention (`--min-share 0`) | 4B: 61, 8B: 60 | 4B: 9/61 (15%), 8B: 7/60 (12%) |
| Most mentions hedged (`--min-share 0.5`, default) | 4B: 4, 8B: 4 | too few to report |

The loose rule says notes drop ~85% of hedges. A hand-check of the 8B "drops"
says that number is wrong: in the median case only 11% of the documents'
mentions of the answer are hedged, and the hedge usually belongs to another
word or is a citation, not doubt:

- "cuts that affected more than 11,000 workers, which equated to **roughly** 13%" (hedge is on 13%, not 11,000)
- "valued at **approximately** $1.7 billion" (a precise deal value)
- "$226 million, **according to** a regulatory filing" (a citation of a confirmed fact)
- "The polls suggest Macron is **likely** to win" (1 of 53 mentions; the rest report that he won)

RGB's questions are about events that had already happened, and the
documents mostly state the answer as fact. So on RGB, losing hedges cannot be a
main way summaries hurt accuracy. Under the strict rule only 4 of 150 tune
questions qualify, and only one is a real case:

- noise #35: documents say Jeymes Samuel "is **set to** direct" the film.
  Qwen3-4B's note: "**Directed by** Samuel" (a plan became a done deal).
  Qwen3-8B kept it: "Samuel **will** direct" (the script scores this as a
  drop because "will" is deliberately not on the hedge list; it's too common in news).

## Finding 2: notes lose the answer itself as noise rises

Share of questions whose note no longer contains the answer, although the
documents did (`ans-lost`, noise task):

| Noise rate | 0 | 0.2 | 0.4 | 0.6 | 0.8 |
|---|---|---|---|---|---|
| Qwen3-4B | 8% | 13% | 18% | 18% | 44% |
| Qwen3-8B | 10% | 10% | 14% | 21% | 37% |

With 4 of 5 documents off-topic, the 80-word note drops the answer in
about 40% of questions. An answer missing from the note can't be recovered
when answering, so this probably explains a large part of any accuracy drop
(Role C to confirm against the baseline).

Wrong-fact task: notes copy the planted fact as plain fact (e.g. "Apple
acquired WhatsApp in February 2014 for $19.3 billion"). There is nothing for
a hedge flag to catch, because all supplied documents agree on the wrong fact.

## What this means for the source-and-hedge note format

- Keep the hedge flag (it's cheap), but don't sell the format as a fix for
  hedge loss on RGB; RGB has almost none to lose. Report Finding 1 as a result.
- The useful part of the format on RGB is "one fact per line, copy names,
  numbers and dates exactly." Tune it on the 30% split for **answer
  retention** (`ans-lost`) and accuracy, especially at noise 0.4 to 0.8 and on
  integration.
- Proposed tune comparison (Role A runs, Role D scores):
  plain len80 vs. source-hedge v1, Qwen3-4B, noise {0, 0.4, 0.8} + integration.
