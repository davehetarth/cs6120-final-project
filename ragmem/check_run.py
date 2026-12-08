# Group 4: Abhimanyu Bhasin, Jingqi Cao, Hetarth Siddharth Dave, Arvind Dharmesh Parekh
# What it does: checks a finished run. Every item is present, there are no duplicates, the
#   documents match the baseline, every answer used its own note and the labels match RGB's
#   rule. Prints a few examples to read.
# Output: a PASS, WARN or FAIL report on screen, which is the end of each batch log. Exits with
#   an error if any check fails.
# Pipeline: right after each run_summary.py run, before the results go to scoring.

"""Checks a finished run. Use the same config the run used:

    python -m ragmem.check_run --config configs/2_qwen3-4b_len80_tune.yaml --samples 3

FAIL = something is broken, don't hand it over. WARN = worth a look.
At the end it prints a few examples to read.
"""
import argparse
import random
import sys
from collections import Counter

from .data import ROOT
from .notes import NoteCache, NoteFormat, docs_hash, line_count
from .run_summary import cache_path, collect_items, load_config, read_rows, results_path
from .scoring import label

fails = 0


def check(ok, msg, warn=False, detail=""):
    global fails
    if ok:
        status = "PASS"
    elif warn:
        status = "WARN"
    else:
        status = "FAIL"
        fails += 1
    extra = f"  ({detail})" if detail and not ok else ""
    print(f"  {status}  {msg}{extra}")


def key(r):
    return (r["task"], r["qid"], r["noise_rate"])


def check_common(rows, items, rounds):
    # checks that apply to both summary runs and baseline runs
    by_item = {key(it): it for it in items}
    expected = {k + (rnd,) for k in by_item for rnd in range(1, rounds + 1)}
    keys = [key(r) + (r["round"],) for r in rows]
    n = len(rows)

    missing = expected - set(keys)
    check(not missing, f"all {len(expected)} expected answers present",
          detail=f"{len(missing)} missing, run the same config again to finish")
    dupes = [k for k, count in Counter(keys).items() if count > 1]
    check(not dupes, "no duplicate answers", detail=f"{len(dupes)} duplicated")
    extra = set(keys) - expected
    check(not extra, "no answers from outside this config's split/tasks", warn=True, detail=f"{len(extra)} extra")

    known = [r for r in rows if key(r) in by_item]
    # the saved documents should be exactly the ones this item uses
    with_docs = [r for r in known if "docs" in r]
    if with_docs:
        bad = sum(docs_hash(r["docs"]) != by_item[key(r)]["docs_hash"] for r in with_docs)
        check(bad == 0 and len(with_docs) == len(known), "every row includes the exact documents the model read",
              detail=f"{bad} differ, {len(known) - len(with_docs)} missing")
    else:
        print("  note  rows don't include the documents (older run), add them with: python -m ragmem.add_docs <file>")

    relabel = sum(label(r["answer"], by_item[key(r)]["answer"])["correct"] != r["label"] for r in known)
    check(relabel == 0, "stored labels match RGB scoring", detail=f"{relabel} differ")

    empty = sum(not r["answer"].strip() for r in rows)
    check(empty == 0, "no empty answers", warn=empty <= 0.02 * n, detail=f"{empty}/{n}")
    think = sum(r["think_stripped"] for r in rows)
    check(think <= 0.02 * n, "thinking text rarely leaks (it gets stripped anyway)", warn=True,
          detail=f"{think}/{n} had <think> text")
    return by_item


def print_samples(rows, by_item, tasks, n_samples, show_note):
    print("\n  Samples (seed 0): read a few and check they make sense")
    rng = random.Random(0)
    for task in tasks:
        pool = [r for r in rows if r["task"] == task and r["round"] == 1 and key(r) in by_item]
        for r in rng.sample(pool, min(n_samples, len(pool))):
            it = by_item[key(r)]
            print(f"\n  [{task} q{r['qid']} noise={r['noise_rate']}] correct={r['label']} refused={r['refused']}"
                  + (f" words={r['note_words']}" if show_note else ""))
            print(f"    Q:    {it['query']}")
            print(f"    gold: {it['answer']}")
            if show_note:
                print(f"    note: {r['note'][:600]}")
            print(f"    ans:  {r['answer'][:300]}")


def check_summary_run(cfg, fmt, items, words, n_samples):
    out = results_path(cfg, words)
    cache_file = cache_path(cfg, fmt, words)
    print(f"\n== {out.name}  (notes: {cache_file.name})")
    rows = read_rows(out)
    if not rows:
        check(False, "results file exists and has rows", detail=f"{out} missing or empty")
        return
    by_item = check_common(rows, items, cfg["rounds"])
    n = len(rows)

    # every answer should come from its saved note, and every note from the baseline's documents
    cache = NoteCache(cache_file)
    bad_docs = bad_note = 0
    for r in rows:
        if key(r) not in by_item:
            continue
        try:
            note = cache.get(by_item[key(r)], r["round"])
        except RuntimeError:
            bad_docs += 1
            continue
        if note is None or note["note"] != r["note"]:
            bad_note += 1
    check(bad_docs == 0, "every note was written from the baseline's exact documents",
          detail=f"{bad_docs} notes came from different documents")
    check(bad_note == 0, "every answer used its cached note", detail=f"{bad_note} mismatches")
    versions = {r["prompt_version"] for r in rows}
    check(versions == {fmt.version}, f"one prompt version, matching prompts/{fmt.name}.txt now",
          detail=f"found {sorted(versions)}, current is {fmt.version}")

    # note length
    empty = sum(not r["note"].strip() for r in rows)
    check(empty == 0, "no empty notes", warn=empty <= 0.02 * n, detail=f"{empty}/{n}")
    avg_words = sum(r["note_words"] for r in rows) / n
    mf = cfg.get("max_facts")
    if mf:
        over = sum(line_count(r["note"]) > 1.5 * mf for r in rows)
        tiny = sum(0 < line_count(r["note"]) < 2 for r in rows)
        check(over <= 0.05 * n, f"notes within 1.5x the {mf}-line limit (avg {avg_words:.0f} words)",
              warn=True, detail=f"{over}/{n} over")
        check(tiny <= 0.05 * n, "notes not suspiciously short (<2 lines)", warn=True, detail=f"{tiny}/{n} tiny")
    else:
        over = sum(r["note_words"] > 1.5 * words for r in rows)
        tiny = sum(0 < r["note_words"] < 0.2 * words for r in rows)
        check(over <= 0.05 * n, f"notes within 1.5x the {words}-word limit (avg {avg_words:.0f} words)",
              warn=True, detail=f"{over}/{n} over")
        check(tiny <= 0.05 * n, f"notes not suspiciously short (<{0.2 * words:.0f} words)", warn=True,
              detail=f"{tiny}/{n} tiny")

    has_q = sum(by_item[key(r)]["query"].lower() in r["note"].lower() for r in rows if key(r) in by_item)
    check(has_q == 0, "notes never contain the question word for word", warn=True,
          detail=f"{has_q}/{n}, can happen by chance but read a few")

    print_samples(rows, by_item, cfg["tasks"], n_samples, show_note=True)


def check_original_run(cfg, items, n_samples):
    out = results_path(cfg)
    print(f"\n== {out.name}  (original documents = baseline)")
    rows = read_rows(out)
    if not rows:
        check(False, "results file exists and has rows", detail=f"{out} missing or empty")
        return
    by_item = check_common(rows, items, 1)
    bad = sum(r.get("docs_hash") != by_item[key(r)]["docs_hash"] for r in rows if key(r) in by_item)
    check(bad == 0, "every answer used the same documents the summary runs use", detail=f"{bad} differ")
    print_samples(rows, by_item, cfg["tasks"], n_samples, show_note=False)


def main():
    parser = argparse.ArgumentParser(description="check a finished Role A run")
    parser.add_argument("--config", required=True)
    parser.add_argument("--samples", type=int, default=2, help="examples to print per task")
    args = parser.parse_args()

    global fails
    fails = 0
    cfg = load_config(args.config)
    if not str(cfg["out_dir"]).startswith("/"):
        cfg["out_dir"] = str(ROOT / cfg["out_dir"])
    items = collect_items(cfg)

    if cfg["condition"] == "original":
        check_original_run(cfg, items, args.samples)
    else:
        fmt = NoteFormat(cfg["note_format"])
        for words in cfg["lengths"]:
            check_summary_run(cfg, fmt, items, words, args.samples)

    if fails == 0:
        print("\nALL CHECKS PASSED (WARN lines are worth a look but don't block a handover)")
    else:
        print(f"\n{fails} CHECK(S) FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
