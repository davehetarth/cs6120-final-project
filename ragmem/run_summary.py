# Group 4: Abhimanyu Bhasin, Jingqi Cao, Hetarth Siddharth Dave, Arvind Dharmesh Parekh
# What it does: main Role A runner. For each question it builds the same 5 RGB documents as the
#   baseline, has the model write an 80 word note without seeing the question, then answers with
#   RGB's prompt from the note only and scores the answer with RGB's rule. With condition original
#   it skips the note and answers from the documents, which is our baseline.
# Output: one jsonl file per model, condition and split in results, one row per question and
#   noise rate, plus the saved notes in results/notes.
# Pipeline: inference step. Runs after the split is made by make_split.py and before scoring
#   in Script_Role_C/paired_test.py. Launched with explorer/run.sbatch and a config from configs.

"""Role A runner.

Usage:
    python -m ragmem.run_summary --config configs/2_qwen3-4b_len80_tune.yaml

For each task / noise rate / question:
  1. build the same 5 documents the baseline uses (RGB's sampling code, same seed)
  2. the model writes a note from the documents (it does NOT see the question)
  3. the model answers with RGB's normal prompt, but the note replaces the documents
condition: original skips step 2 and answers from the documents (our baseline).

Results are saved as we go, so if a job dies just run the same command again.
"""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import yaml

from .contexts import CONDITIONS, build_messages
from .data import ROOT, TASKS, build_docs, load
from .models import load_model
from .notes import NoteCache, NoteFormat, clean, docs_hash, read_jsonl, write_notes
from .scoring import label, summarize

# Hetarth's frozen 30/70 split (we only read it, never make a new one)
SPLIT_FILE = ROOT / "splits" / "split_30_70.json"
# our task names -> task names in the split file
SPLIT_TASK = {"noise": "noise", "rejection": "noise", "integration": "int", "counterfactual": "fact"}

DEFAULTS = {
    "condition": "summary",   # summary or original (baseline)
    "model": "qwen3-4b",
    "summarizer": None,       # None = same model writes its own notes
    "note_format": "plain",   # which prompts/<name>.txt to use
    "lengths": [80],          # note word limits
    "max_facts": None,        # line limit, only for one-fact-per-line prompts
    "rounds": 1,              # 2 = summarize the note again
    "split": "tune",          # tune, test or all
    "tasks": ["noise", "rejection", "integration", "counterfactual"],
    "noise_rates": {},        # e.g. {noise: [0.0, 0.4, 0.8]}, otherwise RGB's defaults
    "files": {"noise": "en", "rejection": "en"},   # en.json, see DECISIONS.md
    "passage_num": 5,
    "doc_seed": 2333,         # RGB's seed, has to match the baseline
    "batch_size": 8,
    "load_4bit": False,
    "dtype": "float16",
    "max_new_tokens": 256,    # for answers
    "limit": None,            # only use the first N questions per task (for quick tests)
    "out_dir": "results",
}


def load_config(path=None, **overrides):
    cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    user = {}
    if path:
        user = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    for k, v in overrides.items():
        if v is not None:
            user[k] = v

    unknown = set(user) - set(DEFAULTS)
    if unknown:
        raise SystemExit(f"Unknown config keys: {sorted(unknown)}")
    if "files" in user:
        cfg["files"].update(user.pop("files") or {})
    cfg.update(user)

    if cfg["dtype"] not in ["float16", "bfloat16", "auto"]:
        raise SystemExit(f"bad dtype: {cfg['dtype']}")
    if cfg["condition"] not in ["summary", "original"]:
        raise SystemExit(f"bad condition: {cfg['condition']}")
    if cfg["split"] not in ["tune", "test", "all"]:
        raise SystemExit(f"bad split: {cfg['split']}")
    if cfg["summarizer"] is None:
        cfg["summarizer"] = cfg["model"]
    return cfg


def split_ids(task, split):
    if split == "all":
        return None
    if not SPLIT_FILE.exists():
        raise SystemExit(f"Missing {SPLIT_FILE} (copy Hetarth's split file there)")
    split_data = json.loads(SPLIT_FILE.read_text())
    return set(split_data["tasks"][SPLIT_TASK[task]][split])


def collect_items(cfg):
    # one item per (task, noise rate, question) with its documents
    items = []
    for task in cfg["tasks"]:
        fname = cfg["files"].get(task, TASKS[task]["file"])
        questions = load(fname)
        keep = split_ids(task, cfg["split"])
        if keep is not None:
            missing = keep - {int(q["id"]) for q in questions}
            if missing:
                raise SystemExit(f"{len(missing)} {task} ids from the split are not in {fname}.json")
            questions = [q for q in questions if int(q["id"]) in keep]
        if cfg["limit"]:
            questions = questions[:cfg["limit"]]

        rates = cfg["noise_rates"].get(task, TASKS[task]["noise_rates"])
        for nr in rates:
            for q in questions:
                query, answer, docs = build_docs(q, nr, cfg["passage_num"], fname, seed=cfg["doc_seed"])
                items.append({"task": task, "file": fname, "qid": int(q["id"]), "noise_rate": float(nr),
                              "query": query, "answer": answer, "docs": docs, "docs_hash": docs_hash(docs)})
    return items


def tag(cfg, words):
    # name used for the condition column and the results file
    if cfg.get("max_facts"):
        return f"{cfg['note_format']}-f{cfg['max_facts']}"
    if cfg["note_format"] == "plain":
        return f"len{words}"
    return f"{cfg['note_format']}-len{words}"


def results_path(cfg, words=None):
    if cfg["condition"] == "original":
        name = f"{cfg['model']}_original_{cfg['split']}.jsonl"
    else:
        name = f"{cfg['model']}_{tag(cfg, words)}_{cfg['split']}.jsonl"
    return Path(cfg["out_dir"]) / name


def cache_path(cfg, fmt, words):
    limit = f"f{cfg['max_facts']}" if cfg.get("max_facts") else f"len{words}"
    return Path(cfg["out_dir"]) / "notes" / f"{cfg['summarizer']}_{fmt.name}-{limit}_{fmt.version}.jsonl"


def read_rows(path):
    return read_jsonl(path)


def base_row(it, cfg, pred):
    lab = label(pred, it["answer"])
    row = {"qid": it["qid"], "task": it["task"], "model": cfg["model"], "answer": pred,
           "label": lab["correct"], "noise_rate": it["noise_rate"], "split": cfg["split"],
           "file": it["file"], "docs": it["docs"], "docs_hash": it["docs_hash"],
           "dtype": cfg["dtype"], "load_4bit": cfg["load_4bit"]}
    row.update(lab)
    return row


def answer_from_notes(model, items, words, cache, out_path, cfg, fmt, progress=None):
    existing = read_rows(out_path)
    old_versions = {r.get("prompt_version") for r in existing} - {fmt.version}
    if old_versions:
        raise SystemExit(f"{out_path} was made with a different version of prompts/{fmt.name}.txt. "
                         f"Rename or delete it before re-running with the edited prompt.")

    done = {(r["task"], r["qid"], r["noise_rate"], r["round"]) for r in existing}
    todo = []
    for it in items:
        for rnd in range(1, cfg["rounds"] + 1):
            if (it["task"], it["qid"], it["noise_rate"], rnd) not in done:
                todo.append((it, rnd))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as f:
        for i in range(0, len(todo), cfg["batch_size"]):
            batch = todo[i:i + cfg["batch_size"]]
            notes = [cache.get(it, rnd) for it, rnd in batch]
            # the note is the only "document" the model gets
            msgs = [build_messages(it["query"], CONDITIONS["summary"](it["query"], [n["note"]]))
                    for (it, _), n in zip(batch, notes)]
            outputs = model.generate_batch(msgs)
            for (it, rnd), n, raw in zip(batch, notes, outputs):
                pred = clean(raw)
                row = base_row(it, cfg, pred)
                row.update({"condition": tag(cfg, words) + ("" if rnd == 1 else f"-r{rnd}"),
                            "note": n["note"], "length": words, "round": rnd, "note_words": n["note_words"],
                            "summarizer": cfg["summarizer"], "note_format": fmt.name,
                            "prompt_version": fmt.version, "think_stripped": int(pred != raw.strip())})
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if progress:
                progress("answers", i + len(batch), len(todo))
    return len(todo)


def answer_from_docs(model, items, out_path, cfg, progress=None):
    # baseline: same prompt, but with the 5 documents instead of a note
    existing = read_rows(out_path)
    hashes = {(it["task"], it["qid"], it["noise_rate"]): it["docs_hash"] for it in items}
    for r in existing:
        k = (r["task"], r["qid"], r["noise_rate"])
        if r.get("docs_hash") and k in hashes and r["docs_hash"] != hashes[k]:
            raise SystemExit(f"{out_path} has answers made from different documents; rename or delete the file.")

    done = {(r["task"], r["qid"], r["noise_rate"]) for r in existing}
    todo = [it for it in items if (it["task"], it["qid"], it["noise_rate"]) not in done]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as f:
        for i in range(0, len(todo), cfg["batch_size"]):
            batch = todo[i:i + cfg["batch_size"]]
            msgs = [build_messages(it["query"], CONDITIONS["original"](it["query"], it["docs"])) for it in batch]
            outputs = model.generate_batch(msgs)
            for it, raw in zip(batch, outputs):
                pred = clean(raw)
                row = base_row(it, cfg, pred)
                row.update({"condition": "original", "note": "", "length": None, "round": 1,
                            "note_words": None, "think_stripped": int(pred != raw.strip())})
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if progress:
                progress("answers", i + len(batch), len(todo))
    return len(todo)


def report(out_path, words):
    # quick table at the end of a run (Cao's script does the real scoring)
    groups = defaultdict(list)
    for r in read_rows(out_path):
        groups[(r["task"], r["noise_rate"], r["round"])].append(r)
    print(f"\n{out_path.name}")
    print(f"{'task':15s} {'noise':>5s} {'rnd':>3s} {'n':>4s} {'metric':>15s} {'value':>6s} "
          f"{'false_ref':>9s} {'words':>5s} {'over':>4s}")
    for (task, nr, rnd), rows in sorted(groups.items()):
        s = summarize(rows, task, nr)
        metric = "rejection_rate" if "rejection_rate" in s else "accuracy"
        fr = s.get("false_refusal_rate", {}).get("mean")
        fr = "" if fr is None else f"{fr:.2f}"
        if all(r.get("note_words") is not None for r in rows):
            avg_words = f"{sum(r['note_words'] for r in rows) / len(rows):.0f}"
            over = str(sum(r["note_words"] > 1.5 * words for r in rows)) if words else "-"
        else:
            avg_words, over = "-", "-"
        print(f"{task:15s} {nr:5.1f} {rnd:3d} {s['n']:4d} {metric:>15s} {s[metric]['mean']:6.2f} "
              f"{fr:>9s} {avg_words:>5s} {over:>4s}")


def make_progress():
    start = time.time()
    last_print = [0.0]

    def show(step, done, total):
        now = time.time()
        if done == total or now - last_print[0] > 30:
            last_print[0] = now
            per_item = (now - start) / max(done, 1)
            mins_left = per_item * (total - done) / 60
            print(f"  {step}: {done}/{total}  ({per_item:.1f}s each, ~{mins_left:.0f} min left)", flush=True)
    return show


def run(cfg, model_factory=load_model, quiet=False):
    if not Path(cfg["out_dir"]).is_absolute():
        cfg = dict(cfg, out_dir=str(ROOT / cfg["out_dir"]))
    items = collect_items(cfg)
    files = {t: cfg["files"].get(t, TASKS[t]["file"]) for t in cfg["tasks"]}
    model_args = dict(load_4bit=cfg["load_4bit"], max_new_tokens=cfg["max_new_tokens"], dtype=cfg["dtype"])

    if cfg["condition"] == "original":
        print(f"{len(items)} items | ORIGINAL DOCUMENTS (baseline) | split={cfg['split']} | "
              f"model={cfg['model']} | dtype={cfg['dtype']} | data={files}", flush=True)
        model = model_factory(cfg["model"], **model_args)
        t0 = time.time()
        out_path = results_path(cfg)
        n = answer_from_docs(model, items, out_path, cfg, progress=None if quiet else make_progress())
        print(f"original: {n} new answers in {(time.time() - t0) / 60:.1f} min")
        report(out_path, None)
        return [out_path]

    fmt = NoteFormat(cfg["note_format"])
    if fmt.uses_facts and not cfg["max_facts"]:
        raise SystemExit(f"prompts/{fmt.name}.txt limits notes by lines: set max_facts in the config")
    if cfg["max_facts"] and not fmt.uses_facts:
        raise SystemExit(f"max_facts is set, but prompts/{fmt.name}.txt has no {{max_facts}} placeholder")
    if cfg["max_facts"] and len(cfg["lengths"]) != 1:
        raise SystemExit("with max_facts, give just one value in lengths")

    limit = f"max_facts={cfg['max_facts']}" if cfg["max_facts"] else f"lengths={cfg['lengths']}"
    print(f"{len(items)} items | split={cfg['split']} | answerer={cfg['model']} | summarizer={cfg['summarizer']} | "
          f"format={fmt.name} (prompt {fmt.version}{', one note per document' if fmt.per_doc else ''}) | "
          f"{limit} | rounds={cfg['rounds']} | data={files}", flush=True)

    answerer = model_factory(cfg["model"], **model_args)
    if cfg["summarizer"] == cfg["model"]:
        summarizer = answerer
    else:
        summarizer = model_factory(cfg["summarizer"], **model_args)

    out_paths = []
    for words in cfg["lengths"]:
        t0 = time.time()
        cache = NoteCache(cache_path(cfg, fmt, words))
        made = write_notes(summarizer, items, words, cfg["rounds"], cfg["batch_size"], cache, fmt,
                           cfg["summarizer"], progress=None if quiet else make_progress(),
                           max_facts=cfg["max_facts"])
        out_path = results_path(cfg, words)
        n = answer_from_notes(answerer, items, words, cache, out_path, cfg, fmt,
                              progress=None if quiet else make_progress())
        print(f"{tag(cfg, words)}: {made} new notes, {n} new answers in {(time.time() - t0) / 60:.1f} min")
        report(out_path, None if cfg["max_facts"] else words)
        out_paths.append(out_path)
    return out_paths


def main():
    parser = argparse.ArgumentParser(description="Role A: write notes, then answer from them")
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", help="use a different model than the config")
    parser.add_argument("--limit", type=int, help="only the first N questions per task")
    args = parser.parse_args()
    run(load_config(args.config, model=args.model, limit=args.limit))


if __name__ == "__main__":
    main()
