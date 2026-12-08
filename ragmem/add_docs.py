# Group 4: Abhimanyu Bhasin, Jingqi Cao, Hetarth Siddharth Dave, Arvind Dharmesh Parekh
# What it does: adds the 5 documents to result files that were made before each row stored
#   them. Rebuilds the documents with RGB's fixed seed and checks them against the fingerprints
#   saved during the run.
# Output: updates the given results files and keeps a .bak backup of each.
# Pipeline: one time fix after inference, used on the first three tune files.

"""Adds the documents to result files from before we saved them in each row.

    python -m ragmem.add_docs results/qwen3-4b_len80_tune.jsonl results/qwen3-8b_len80_tune.jsonl

No rerun needed: RGB picks the documents with a fixed seed, so we can rebuild them.
Each rebuilt set is checked against the fingerprint saved during the run (in the row, or
in the notes cache) and the file is only changed if everything matches. The old file is
kept as <name>.bak.
"""
import argparse
import json
from pathlib import Path

from .data import ROOT, build_docs, load
from .notes import docs_hash, read_jsonl


def hashes_from_notes(notes_dir):
    # (task, qid, noise_rate) -> document fingerprints saved in the notes caches
    found = {}
    for f in sorted(Path(notes_dir).glob("*.jsonl")):
        for r in read_jsonl(f):
            k = (r["task"], int(r["qid"]), float(r["noise_rate"]))
            found.setdefault(k, set()).add(r["docs_hash"])
    return found


def add_docs(path, notes_dir, passage_num=5, doc_seed=2333):
    path = Path(path)
    rows = read_jsonl(path)
    if not rows:
        raise SystemExit(f"{path} is missing or empty")
    note_hashes = hashes_from_notes(notes_dir) if notes_dir else {}
    questions = {}
    verified = 0

    for r in rows:
        fname = r["file"]
        if fname not in questions:
            questions[fname] = {int(q["id"]): q for q in load(fname)}
        q = questions[fname][int(r["qid"])]
        _, _, docs = build_docs(q, float(r["noise_rate"]), passage_num, fname, seed=doc_seed)
        h = docs_hash(docs)

        ok = False
        if "docs_hash" in r:
            if r["docs_hash"] != h:
                raise SystemExit(f"{path.name}: {r['task']} q{r['qid']} noise={r['noise_rate']} rebuilt documents "
                                 f"don't match the run's fingerprint. Nothing was changed.")
            ok = True
        k = (r["task"], int(r["qid"]), float(r["noise_rate"]))
        if k in note_hashes:
            if h not in note_hashes[k]:
                raise SystemExit(f"{path.name}: {r['task']} q{r['qid']} noise={r['noise_rate']} rebuilt documents "
                                 f"don't match the notes cache. Nothing was changed.")
            ok = True
        if ok:
            verified += 1
        r["docs"] = docs
        r["docs_hash"] = h

    backup = path.with_suffix(path.suffix + ".bak")
    if not backup.exists():
        path.replace(backup)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    unverified = len(rows) - verified
    print(f"{path.name}: added documents to {len(rows)} rows (verified: {verified}; unverified: {unverified}). "
          f"Backup: {backup.name}")
    return unverified


def main():
    parser = argparse.ArgumentParser(description="add the documents to old result files")
    parser.add_argument("files", nargs="+")
    parser.add_argument("--notes-dir", default=str(ROOT / "results" / "notes"))
    args = parser.parse_args()
    total = 0
    for f in args.files:
        total += add_docs(f, args.notes_dir)
    if total:
        print(f"WARNING: {total} rows had no saved fingerprint to check against")


if __name__ == "__main__":
    main()
