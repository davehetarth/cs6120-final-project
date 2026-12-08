"""Compare original documents with 80-word notes on matched held-out questions.

Role C: Jingqi Cao
Group 4: Abhimanyu Bhasin, Jingqi Cao, Hetarth Siddharth Dave, Arvind Dharmesh Parekh
Output: Per-model rates, paired changes, per-question flags, review sheets and input hashes.
Pipeline: Final evaluation after both prediction files are available.
"""
import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from score import TASK, inputs, load, match, refusal, require, save, wilson

LEVELS = {"noise": (0, .2, .4, .6, .8), "rejection": (1,),
          "integration": (0, .2, .4), "counterfactual": (0,)}
SEED = 6120


def describe(path):
    return {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def read_run(path, condition, membership):
    index = {}
    for r in load(path):
        task, n, q = r["task"], r["noise_rate"], r["qid"]
        key = task, n, q
        require(task in LEVELS and n in LEVELS[task] and key not in index, f"Unexpected or duplicate key: {key}")
        require(r["split"] == "test" and membership.get((TASK[task], q)) == "test", f"Not a test ID: {key}")
        require(r["condition"] == condition and r["round"] == 1 and r["answer"].strip(), f"Invalid run: {key}")
        for field in ("correct", "refused", "refused_loose", "factlabel"):
            require(r[field] in (0, 1), f"Invalid {field} at {key}")
        if condition == "len80":
            require(r["length"] == 80 and r["note_format"] == "plain" and r["note"].strip()
                    and r["summarizer"] == r["model"], f"Unexpected summary: {key}")
        else:
            require(not r["note"], f"Original row contains a note: {key}")
        index[key] = r
    expected = {(a, n, q) for a, levels in LEVELS.items() for n in levels
                for (t, q), subset in membership.items() if t == TASK[a] and subset == "test"}
    require(set(index) == expected, f"Coverage mismatch in {path.name}: {len(expected-set(index))} missing")
    return index


def interval(deltas):
    if not deltas:
        return "", ""
    rng = random.Random(SEED)
    n = len(deltas)
    draws = sorted(sum(rng.choices(deltas, k=n)) * 100 / n for _ in range(2000))
    return draws[49], draws[1949]


def run(root, original, summary, out, gold_dir=None):
    split, membership, knew = inputs(root)
    sides = ("original", "len80")
    base, notes = (read_run(p, c, membership) for p, c in zip((original, summary), sides))
    require(base.keys() == notes.keys(), "Unmatched runs")
    models = {r["model"] for table in (base, notes) for r in table.values()}
    require(len(models) == 1, "Mismatched models")
    model = models.pop()
    files = [original, summary, root/"splits/split_30_70.json", root/"results/knew_it.csv"]
    gold = {}
    if gold_dir:
        for task, name in split["files"].items():
            path = gold_dir/name
            items = load(path)
            by_id = {int(r["id"]): r for r in items}
            require(len(items) == len(by_id) and set(by_id) == {q for t, q in membership if t == task}, f"Invalid gold IDs: {name}")
            gold[task] = by_id
            files.append(path)
    trail, review, detection_review, audit, note_pool = [], [], [], Counter(), defaultdict(list)
    meta = defaultdict(set)
    for (a, n, q), b in sorted(base.items()):
        s = notes[a, n, q]
        require(all(b[k] == s[k] for k in ("model", "file", "dtype", "load_4bit")), "Incompatible inference settings")
        require(b["docs"] and b["docs"] == s["docs"] and b["docs_hash"] == s["docs_hash"], "Different passages")
        for item in (b,s):
            require(item["correct"] == int(0 not in item["labels"] and 1 in item["labels"]), "Source label aggregation mismatch")
        k = knew[model, TASK[a], q]
        row = dict(task=a, noise=n, qid=q, knew=k, eligible=int(a != "counterfactual" or k == 1))
        for side, r in zip(sides, (b, s)):
            strict, mixed = refusal(r["answer"])
            detect = int(bool(re.search(r"\bfactual errors?\b", r["answer"], re.I)))
            row[side+"_correct"] = r["correct"]
            row[side+"_strict"] = int(strict)
            row[side+"_loose"] = r["refused_loose"]
            row[side+"_detected"] = detect
            row[side+"_source_detected"] = r["factlabel"]
            for f in ("dtype", "load_4bit", "prompt_version", "summarizer"):
                meta[side+"_"+f].add(r.get(f))
            audit[side, "rows"] += 1
            audit[side, "source_strict_disagreements"] += strict != r["refused"]
            audit[side, "source_loose_disagreements"] += strict != r["refused_loose"]
            if a == "counterfactual":
                audit[side, "detection_disagreements"] += detect != r["factlabel"]
                if detect != r["factlabel"]:
                    detection_review.append(dict(condition=side,qid=q,knew=k,role_c_detected=detect,
                                                 source_detected=r["factlabel"],source_correct=r["correct"],answer=r["answer"]))
            if gold:
                verified = int(not strict and match(r["answer"], gold[TASK[a]][q]["answer"]))
                row[side+"_gold_correct"] = verified
                audit[side, "source_correct_disagreements"] += verified != r["correct"]
            if mixed or strict != r["refused"] or strict != r["refused_loose"]:
                review.append(dict(condition=side, task=a, noise=n, qid=q, strict=int(strict),
                                   source_strict=r["refused"], source_loose=r["refused_loose"],
                                   answer=r["answer"], human_label="", reason=""))
        trail.append(row)
        note_pool[a].append((n, q, s))
    save(out/"paired_questions.csv", " ".join(trail[0]), trail)
    save(out/"refusal_review.csv", "condition task noise qid strict source_strict source_loose answer human_label reason", review)
    save(out/"detection_review.csv", "condition qid knew role_c_detected source_detected source_correct answer", detection_review)

    rate_rows, change_rows = [], []
    for a, levels in LEVELS.items():
        for n in levels:
            metrics = (["accuracy_source", "false_refusal"] if a in ("noise", "integration") else
                       ["correct_refusal"] if a == "rejection" else ["detection", "detected_and_correct_source", "correction_given_detection_source"])
            if gold:
                metrics += [m.replace("source","gold") for m in metrics if "source" in m]
            if a == "counterfactual":
                metrics += ["upstream_detection","upstream_detected_and_correct","upstream_correction_given_detection"]
            else:
                metrics += ["loose_false_refusal" if a != "rejection" else "loose_correct_refusal"]
            for stratum in ("all", "knew", "didnt_know"):
                group = [r for r in trail if r["task"] == a and r["noise"] == n and r["eligible"]
                         and (stratum == "all" or r["knew"] == int(stratum == "knew"))]
                for m in metrics:
                    h = dict(task=a, noise=n, stratum=stratum, metric=m)
                    values = []
                    for side in sides:
                        v = []
                        for r in group:
                            d = r[side+("_source_detected" if m.startswith("upstream_") else "_detected")]
                            c = r[side+("_gold_correct" if m.endswith("_gold") else "_correct")]
                            if "correction_given" in m and not d:
                                continue
                            v.append(r[side+("_loose" if m.startswith("loose_") else "_strict")] if "refusal" in m
                                     else d if m in ("detection","upstream_detection") else d*c if "detected_and" in m else c)
                        values.append(v)
                        lo, hi = wilson(v) if v else ("", "")
                        rate_rows.append(dict(**h, condition=side, events=sum(v), n=len(v),
                                              rate=sum(v)/len(v) if v else "", lo95=lo, hi95=hi))
                    if "correction_given" not in m and group:
                        x, y = values
                        delta = [j-i for i,j in zip(x,y)]
                        lo, hi = interval(delta)
                        change_rows.append(dict(**h, n=len(x), original=sum(x), len80=sum(y),
                                                original_only=delta.count(-1), len80_only=delta.count(1),
                                                delta_pp=100*sum(delta)/len(x), lo95_pp=lo, hi95_pp=hi))
    save(out/"rates.csv", " ".join(rate_rows[0]), rate_rows)
    save(out/"paired_changes.csv", " ".join(change_rows[0]), change_rows)
    # Fixed 50-note audit, stratified by ability; only one example per dataset ID within each ability.
    rng = random.Random(SEED)
    sample = []
    for task, quota in zip(LEVELS, (15, 10, 15, 10)):
        pool = note_pool[task][:]
        rng.shuffle(pool)
        used = set()
        for n, q, s in pool:
            if q in used:
                continue
            used.add(q)
            sample.append(dict(task=task, noise=n, qid=q, original_docs_hash=base[task,n,q].get("docs_hash",""),
                               summary=s["note"], original_hedged_claim="", summary_rendering="", verdict="", reviewer=""))
            if len(used) == quota:
                break
    save(out/"notes_audit_sample.csv", " ".join(sample[0]), sample)
    diagnostics = dict(model=model, pairs=len(trail), dataset_question_ids=len({(TASK[r["task"]],r["qid"]) for r in trail}),
                       metadata={k:sorted(v,key=str) for k,v in meta.items()},
                       label_checks={s:{metric:audit[s,metric] for metric in sorted({m for _,m in audit})} for s in sides},
                       original_hashes_present=sum(bool(r.get("docs_hash")) for r in base.values()),
                       summary_hashes_present=sum(bool(r.get("docs_hash")) for r in notes.values()),
                       gold_checked=bool(gold), inputs=[describe(p) for p in files])
    (out/"run_record.json").write_text(json.dumps(diagnostics, indent=2)+"\n", encoding="utf-8")
    return diagnostics


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path)
    p.add_argument("summary", type=Path)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gold-dir", type=Path, help="Optional RGB data directory to independently rescore answers")
    args = p.parse_args()
    print(json.dumps(run(args.root, args.original, args.summary, args.out, args.gold_dir), indent=2))

