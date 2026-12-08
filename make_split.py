# Group 4: Abhimanyu Bhasin, Jingqi Cao, Hetarth Siddharth Dave, Arvind Dharmesh Parekh
# What it does: makes the frozen 30 percent tune and 70 percent test split of RGB's English
#   questions, per task, with seed 6120. Refuses to run again if the split file already exists.
# Output: splits/split_30_70.json
# Pipeline: first step, run once before everything else. Every later step reads this split.

"""Create the frozen 30/70 tune/test split of RGB English questions.

Run ONCE, commit splits/split_30_70.json, and never regenerate it.
Usage:  python make_split.py --rgb-dir third_party/RGB/data
"""
import argparse
import json
import random
from pathlib import Path

SEED = 6120
TUNE_FRACTION = 0.30
# Confirm with the team which noise file to use (en.json or en_refine.json).
TASK_FILES = {"noise": "en.json", "int": "en_int.json", "fact": "en_fact.json"}


def load_rgb(path):
    """RGB files are JSON Lines (one question per line); fall back to a JSON list."""
    text = Path(path).read_text(encoding="utf-8").strip()
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rgb-dir", required=True)
    ap.add_argument("--out", default="splits/split_30_70.json")
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists. The split is frozen; do not regenerate.")

    split = {"seed": SEED, "tune_fraction": TUNE_FRACTION, "files": TASK_FILES, "tasks": {}}
    for task, fname in TASK_FILES.items():
        ids = sorted(int(q["id"]) for q in load_rgb(Path(args.rgb_dir) / fname))
        assert len(ids) == len(set(ids)), f"duplicate ids in {fname}"
        # Separate RNG per task, so each task is split 30/70 on its own (stratified).
        rng = random.Random(f"{SEED}-{task}")
        shuffled = ids[:]
        rng.shuffle(shuffled)
        n_tune = round(len(ids) * TUNE_FRACTION)
        split["tasks"][task] = {
            "tune": sorted(shuffled[:n_tune]),
            "test": sorted(shuffled[n_tune:]),
        }
        print(f"{task:6s} {fname:16s} total={len(ids)} tune={n_tune} test={len(ids) - n_tune}")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(split, indent=1))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
