# Group 4: Abhimanyu Bhasin, Jingqi Cao, Hetarth Siddharth Dave, Arvind Dharmesh Parekh
# What it does: hedge analysis. Checks whether the documents hedge the answer, and whether the
#   note keeps that hedge, using the documents stored in each result row.
# Output: results/hedge_stats_tune.json from the stats command, and for each scored run a file
#   in results ending in _hedges.jsonl, plus a summary table on screen.
# Pipeline: last step, after the note runs. Its findings are in results/ROLE_D_findings.md.

"""Do summary notes keep the hedges the documents put on the answer? (Role D)

Usage:
  python hedge_survival.py stats
  python hedge_survival.py score runs/qwen3-4b_len80_tune.jsonl [more.jsonl ...]
  python hedge_survival.py score runs/*.jsonl --docs-from-pool   # rows without a `docs` field
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from hedges import answer_contexts, find_hedges, is_hedged
from make_split import TASK_FILES, load_rgb

RESULTS = Path("results")
SPLIT = Path("splits/split_30_70.json")
TASK_ALIASES = {"integration": "int", "counterfactual": "fact"}
SKIP_TASKS = {"rejection"}


def load_questions(rgb_dir):
    return {(task, int(q["id"])): q
            for task, fname in TASK_FILES.items()
            for q in load_rgb(Path(rgb_dir) / fname)}


def tracked_claim(task, q):
    # In the wrong-fact task the documents state the planted fake answer.
    return q["fakeanswer"] if task == "fact" else q["answer"]


def doc_pool(task, q):
    if task == "int":
        return [d for group in q["positive"] for d in group]
    return q["positive_wrong"] if task == "fact" else q["positive"]


def per_100_words(text):
    words = len(text.split())
    return 100 * len(find_hedges(text)) / words if words else 0.0


def score_row(row, q, docs, min_share=0.5):
    claim = tracked_claim(row["task"], q)
    doc_ctx = [s for d in docs for s in answer_contexts(d, claim)]
    hedged_doc_ctx = [s for s in doc_ctx if is_hedged(s)]
    # A lone hedge among many plain mentions ("roughly 13%" next to "11,000")
    # doesn't put the answer in doubt, so require a share of mentions.
    docs_hedge = bool(hedged_doc_ctx) and len(hedged_doc_ctx) / len(doc_ctx) >= min_share
    note = row["note"] or ""
    note_ctx = answer_contexts(note, claim)
    flagged = any("hedged: yes" in line.lower()
                  for line in note.splitlines() if answer_contexts(line, claim))
    note_hedged = flagged or any(is_hedged(s) for s in note_ctx)

    if not doc_ctx:
        status = "no_answer_in_docs"
    elif not note_ctx:
        status = "answer_missing_from_note"
    elif docs_hedge:
        status = "kept" if note_hedged else "dropped"
    else:
        status = "added" if note_hedged else "unhedged"

    src_words = {w for s in hedged_doc_ctx for _, _, w in find_hedges(s)}
    note_words = {w for s in note_ctx for _, _, w in find_hedges(s)}
    return {
        "qid": row["qid"], "task": row["task"], "model": row["model"],
        "condition": row["condition"], "noise_rate": row.get("noise_rate"),
        "status": status,
        "doc_hedged_share": round(len(hedged_doc_ctx) / len(doc_ctx), 2) if doc_ctx else None,
        "dropped_words": sorted(src_words - note_words) if status == "dropped" else [],
        "docs_per_100w": round(per_100_words(" ".join(docs)), 2),
        "note_per_100w": round(per_100_words(note), 2),
    }


def score(args):
    questions = load_questions(args.rgb_dir)
    RESULTS.mkdir(exist_ok=True)
    groups = defaultdict(list)
    for path in args.runs:
        scored = []
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line:
                continue
            row = json.loads(line)
            row["task"] = TASK_ALIASES.get(row["task"], row["task"])
            if row["task"] in SKIP_TASKS:
                continue
            q = questions[(row["task"], int(row["qid"]))]
            if "docs" in row:
                docs = row["docs"]
            elif args.docs_from_pool:
                # RGB samples 5 of ~9 documents at random; the pool over-counts hedges.
                docs = doc_pool(row["task"], q)
            else:
                raise SystemExit(f"{path}: rows have no 'docs' field; add them or pass --docs-from-pool.")
            scored.append(score_row(row, q, docs, args.min_share))
        suffix = "_hedges_pool" if args.docs_from_pool else "_hedges"
        out = RESULTS / f"{Path(path).stem}{suffix}.jsonl"
        out.write_text("".join(json.dumps(r) + "\n" for r in scored))
        for r in scored:
            groups[(r["model"], r["condition"], r["task"], r["noise_rate"])].append(r)
        print(f"Wrote {out}")

    if args.docs_from_pool:
        print("\nDocument side = every on-topic RGB document, not the 5 the model saw.")
    print(f"\n{'model':10s} {'condition':10s} {'task':5s} {'noise':>5s} {'kept':>9s} {'kept%':>6s}"
          f" {'ans-lost':>8s} {'hedge/100w docs->note':>22s}  most dropped")
    for (m, c, t, nr), rs in sorted(groups.items(), key=lambda kv: tuple(map(str, kv[0]))):
        st = Counter(r["status"] for r in rs)
        judged = st["kept"] + st["dropped"]
        kept = f"{100 * st['kept'] / judged:.0f}%" if judged else "-"
        has_ans = len(rs) - st["no_answer_in_docs"]
        lost = f"{100 * st['answer_missing_from_note'] / has_ans:.0f}%" if has_ans else "-"
        dens = (f"{sum(r['docs_per_100w'] for r in rs) / len(rs):.2f} -> "
                f"{sum(r['note_per_100w'] for r in rs) / len(rs):.2f}")
        top = ", ".join(w for w, _ in Counter(
            w for r in rs for w in r["dropped_words"]).most_common(3))
        print(f"{m:10s} {c:10s} {t:5s} {'' if nr is None else nr:>5} {st['kept']:>4d}/{judged:<4d} {kept:>6s}"
              f" {lost:>8s} {dens:>22s}  {top}")


def stats(args):
    questions = load_questions(args.rgb_dir)
    tune = json.loads(SPLIT.read_text())["tasks"]
    report = {}
    for task in TASK_FILES:
        n_hedged, words, examples = 0, Counter(), []
        ids = tune[task]["tune"]
        for qid in ids:
            q = questions[(task, qid)]
            ctx = [s for d in doc_pool(task, q) for s in answer_contexts(d, tracked_claim(task, q))]
            hedged = [s for s in ctx if is_hedged(s)]
            n_hedged += bool(hedged)
            words.update({w for s in hedged for _, _, w in find_hedges(s)})
            if hedged and len(examples) < args.examples:
                examples.append({"qid": qid, "query": q["query"], "context": hedged[0]})
        report[task] = {"tune_questions": len(ids), "answer_hedged": n_hedged,
                        "top_hedges": words.most_common(15), "examples": examples}
        print(f"\n== {task}: {n_hedged}/{len(ids)} tune questions "
              f"({100 * n_hedged / len(ids):.0f}%) have a hedge next to the answer")
        print("   top hedges:", ", ".join(f"{w} ({n})" for w, n in words.most_common(10)))
        for e in examples:
            print(f"   [{e['qid']}] {e['context'][:160]}")
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "hedge_stats_tune.json"
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stats")
    s.add_argument("--rgb-dir", default="third_party/RGB/data")
    s.add_argument("--examples", type=int, default=3)
    c = sub.add_parser("score")
    c.add_argument("runs", nargs="+")
    c.add_argument("--rgb-dir", default="third_party/RGB/data")
    c.add_argument("--docs-from-pool", action="store_true")
    c.add_argument("--min-share", type=float, default=0.5,
                   help="share of the documents' answer mentions that must be hedged (0 = any)")
    a = ap.parse_args()
    stats(a) if a.cmd == "stats" else score(a)
