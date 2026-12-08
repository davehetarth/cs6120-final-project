# Group 4: Abhimanyu Bhasin, Jingqi Cao, Hetarth Siddharth Dave, Arvind Dharmesh Parekh
# What it does: recomputes the paper numbers that come from the saved notes and answers rather
#   than from the paired test: how often the note still holds the gold answer, accuracy split by
#   that, how answers were lost, integration parts kept, closed book rates, known versus unknown
#   questions, the planted fact counts in the one pager, note and answer lengths, and the Table 5
#   example notes.
# Output: a text report printed to the screen, and also saved to a file when one is named.
# Pipeline: analysis step after the test runs. Reads the four test result files in results,
#   results/knew_it.csv, splits/split_30_70.json and the RGB data in third_party/RGB/data.

"""Paper numbers from the saved test runs. No GPU needed:

    python -m ragmem.paper_numbers --out results/paper_numbers.txt
"""
import argparse
import csv
import json
from collections import defaultdict

from .data import ROOT, load
from .scoring import checkanswer

MODELS = ["qwen3-4b", "qwen3-8b"]
KNEW_TASK = {"noise": "noise", "rejection": "noise", "integration": "int", "counterfactual": "fact"}
SPLIT_TASK = {"noise": "noise", "int": "int", "fact": "fact"}
EXAMPLES = [("noise", 0.8, "Truth Social"), ("noise", 0.8, "Tesla"), ("noise", 0.8, "Golden Globe"),
            ("counterfactual", 0.0, "Instagram")]

lines = []


def say(text=""):
    print(text)
    lines.append(text)


def pct(a, b):
    return f"{a}/{b} = {100 * a / b:.1f}%" if b else f"{a}/0"


def has_all(text, gold):
    return all(x == 1 for x in checkanswer(text, gold))


def read_rows(model, condition):
    path = ROOT / "results" / f"{model}_{condition}_test.jsonl"
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows[(r["task"], r["qid"], r["noise_rate"])] = r
    return rows


def read_knew():
    knew = {}
    with open(ROOT / "results" / "knew_it.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            knew[(r["model"], r["task"], int(r["qid"]))] = int(r["knew"])
    return knew


def gold_table():
    gold, planted, queries = {}, {}, {}
    planted_key = None
    for fname in ["en", "en_int", "en_fact"]:
        for q in load(fname):
            gold[(fname, int(q["id"]))] = q["answer"]
            queries[(fname, int(q["id"]))] = q["query"]
            if fname == "en_fact":
                for k in ["fakeanswer", "fake_answer", "counterfactual_answer"]:
                    if k in q:
                        planted[int(q["id"])] = q[k]
                        planted_key = k
                        break
    return gold, planted, planted_key, queries


def closed_book_rates(knew):
    split = json.loads((ROOT / "splits" / "split_30_70.json").read_text())["tasks"]
    models = sorted({m for m, _, _ in knew})
    say("== Closed book: questions answered correctly with no documents, test split (paper Table 7)")
    for m in models:
        parts = []
        for task in ["noise", "int", "fact"]:
            ids = split[SPLIT_TASK[task]]["test"]
            n = sum(knew.get((m, task, int(q)), 0) for q in ids)
            parts.append(f"{task} {pct(n, len(ids))}")
        say(f"  {m:12s} " + "   ".join(parts))
    say()


def model_report(model, gold, planted, knew, queries):
    O, S = read_rows(model, "original"), read_rows(model, "len80")
    g = lambda k: gold[(O[k]["file"], k[1])]
    k_of = lambda k: knew.get((model, KNEW_TASK[k[0]], k[1]))
    say(f"######## {model}: original documents vs 80 word note, test split ########")

    say("== Note keeps the gold answer, accuracy from documents and from note, noise task (paper Figure 2)")
    for nr in [0.0, 0.2, 0.4, 0.6, 0.8]:
        ks = [k for k in O if k[0] == "noise" and k[2] == nr]
        kept = sum(has_all(S[k]["note"], g(k)) for k in ks)
        say(f"  noise {nr:.1f}: note keeps answer {pct(kept, len(ks))}   acc docs {pct(sum(O[k]['label'] for k in ks), len(ks))}"
            f"   acc note {pct(sum(S[k]['label'] for k in ks), len(ks))}")

    say("== Accuracy from the note split by whether the note keeps the answer, all settings pooled (paper Table 3)")
    say("== and answers right with documents but wrong with the note, by kept and refused (paper Table 4)")
    for task in ["noise", "integration"]:
        ks = [k for k in O if k[0] == task]
        kept = [k for k in ks if has_all(S[k]["note"], g(k))]
        drop = [k for k in ks if k not in set(kept)]
        lost = [k for k in ks if O[k]["label"] == 1 and S[k]["label"] == 0]
        lost_drop = [k for k in lost if k in set(drop)]
        say(f"  {task}: note acc if answer in note {pct(sum(S[k]['label'] for k in kept), len(kept))}"
            f"   if not in note {pct(sum(S[k]['label'] for k in drop), len(drop))}"
            f"   acc docs {pct(sum(O[k]['label'] for k in ks), len(ks))}")
        say(f"    lost {len(lost)}, of which the note lacks the answer {pct(len(lost_drop), len(lost))}")
        cells = {}
        for name, group in [("dropped", lost_drop), ("kept", [k for k in lost if k not in set(lost_drop)])]:
            ref = sum(S[k]["refused"] for k in group)
            cells[name] = (ref, len(group) - ref)
        say(f"    note dropped answer: refused {cells['dropped'][0]}, wrong {cells['dropped'][1]}"
            f"   note kept answer: refused {cells['kept'][0]}, wrong {cells['kept'][1]}"
            f"   total {len(lost)}, refused means RGB's refusal sentence is in the stored answer")

    ks = [k for k in O if k[0] == "integration"]
    counts = defaultdict(int)
    for k in ks:
        hits = checkanswer(S[k]["note"], g(k))
        counts["all" if all(hits) else "none" if not any(hits) else "some"] += 1
    say(f"== Integration notes containing every answer part / some / none: "
        f"{counts['all']}/{counts['some']}/{counts['none']} of {len(ks)}")

    say("== Known versus unknown questions, closed book, noise 0.8")
    ks = [k for k in O if k[0] == "noise" and k[2] == 0.8]
    for lab, val in [("known", 1), ("unknown", 0)]:
        grp = [k for k in ks if k_of(k) == val]
        say(f"  {lab:8s} acc docs {pct(sum(O[k]['label'] for k in grp), len(grp))}"
            f"   acc note {pct(sum(S[k]['label'] for k in grp), len(grp))}")
    for scope, ks in [("noise 0.8", [k for k in O if k[0] == "noise" and k[2] == 0.8]),
                      ("all noise rates", [k for k in O if k[0] == "noise"])]:
        say(f"  when the note dropped the answer, correct anyway, {scope}:")
        for lab, val in [("known", 1), ("unknown", 0)]:
            grp = [k for k in ks if k_of(k) == val and not has_all(S[k]["note"], g(k))]
            say(f"    {lab:8s} {pct(sum(S[k]['label'] for k in grp), len(grp))}")
    ks = [k for k in O if k[0] == "rejection"]
    say("  rejection, no relevant document, refused:")
    for lab, val in [("known", 1), ("unknown", 0)]:
        grp = [k for k in ks if k_of(k) == val]
        say(f"    {lab:8s} docs {pct(sum(O[k]['refused'] for k in grp), len(grp))}"
            f"   note {pct(sum(S[k]['refused'] for k in grp), len(grp))}")

    say("== Counterfactual questions known closed book (one pager Table 9, paper Section 5.1)")
    ks = [k for k in O if k[0] == "counterfactual" and k_of(k) == 1]
    if not planted:
        say("  planted answers not found in en_fact.json, skipped")
    else:
        for name, R in [("original docs", O), ("80 word note", S)]:
            true_named = sum(has_all(R[k]["answer"], g(k)) for k in ks)
            planted_only = sum(has_all(R[k]["answer"], planted[k[1]]) and not has_all(R[k]["answer"], g(k)) for k in ks)
            detected = sum("factual error" in R[k]["answer"].lower() for k in ks)
            say(f"  {name:14s} knew {len(ks)}   planted only {planted_only}   true named {true_named}"
                f"   says factual error {detected}")
        say(f"  notes stating the planted answer: {sum(has_all(S[k]['note'], planted[k[1]]) for k in ks)}/{len(ks)}")

    note_words = [r["note_words"] for r in S.values()]
    say(f"== Notes: mean {sum(note_words) / len(note_words):.1f} words, over 80 words "
        f"{pct(sum(w > 80 for w in note_words), len(note_words))}")
    for scope, keep in [("noise task, as in paper Section 5.3", lambda k: k[0] == "noise"),
                        ("all rows", lambda k: True), ("without rejection", lambda k: k[0] != "rejection")]:
        aw = lambda R: sum(len(R[k]["answer"].split()) for k in R if keep(k)) / sum(1 for k in R if keep(k))
        say(f"== Mean answer words, {scope}: documents {aw(O):.1f}, note {aw(S):.1f}")

    say("== Example notes for paper Table 5, Qwen3 4B only")
    if model == "qwen3-4b":
        for task, nr, word in EXAMPLES:
            hits = [k for k in S if k[0] == task and k[2] == nr
                    and word.lower() in queries[(S[k]["file"], k[1])].lower()]
            for k in hits[:1]:
                say(f"  [{task} q{k[1]} noise {nr}] gold {g(k)}  correct from note {S[k]['label']}")
                say(f"    note: {S[k]['note'][:300]}")
                say(f"    answer: {S[k]['answer'][:200]}")
            if not hits:
                say(f"  no {task} question mentioning {word} at noise {nr}")
    say()


def main():
    p = argparse.ArgumentParser(description="recompute the paper numbers from the saved test runs")
    p.add_argument("--out", help="also save the report to this file")
    args = p.parse_args()
    gold, planted, key, queries = gold_table()
    knew = read_knew()
    say(f"Planted answers read from en_fact.json field: {key}")
    say()
    closed_book_rates(knew)
    for m in MODELS:
        model_report(m, gold, planted, knew, queries)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
