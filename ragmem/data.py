# Group 4: Abhimanyu Bhasin, Jingqi Cao, Hetarth Siddharth Dave, Arvind Dharmesh Parekh
# What it does: loads RGB's English data and picks each question's 5 documents with RGB's own
#   sampling code, ported from RGB's evalue.py with seed 2333 for every question. The tune and
#   test split comes from splits/split_30_70.json, made by make_split.py.
# Output: none, this is a helper.
# Pipeline: first step of every run, used by run_summary.py and add_docs.py.

"""RGB data loading and document sampling (ported verbatim from RGB's evalue.py)."""
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "third_party" / "RGB" / "data"

# The four RGB abilities -> which data file they use and the default noise settings.
TASKS = {
    "noise":          {"file": "en_refine", "noise_rates": [0.0, 0.2, 0.4, 0.6, 0.8]},
    "rejection":      {"file": "en_refine", "noise_rates": [1.0]},
    "integration":    {"file": "en_int",    "noise_rates": [0.0, 0.2, 0.4]},
    "counterfactual": {"file": "en_fact",   "noise_rates": [0.0]},
}


def load(name):
    with open(DATA_DIR / f"{name}.json", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def processdata(instance, noise_rate, passage_num, filename, correct_rate=0):
    """Verbatim port of RGB evalue.py::processdata (minus a debug print). Caller must seed `random`."""
    query = instance["query"]
    ans = instance["answer"]

    neg_num = math.ceil(passage_num * noise_rate)
    pos_num = passage_num - neg_num

    if "_int" in filename:
        for i in instance["positive"]:
            random.shuffle(i)
        docs = [i[0] for i in instance["positive"]]
        if len(docs) < pos_num:
            maxnum = max([len(i) for i in instance["positive"]])
            for i in range(1, maxnum):
                for j in instance["positive"]:
                    if len(j) > i:
                        docs.append(j[i])
                        if len(docs) == pos_num:
                            break
                if len(docs) == pos_num:
                    break
        neg_num = passage_num - len(docs)
        if neg_num > 0:
            docs += instance["negative"][:neg_num]
    elif "_fact" in filename:
        correct_num = math.ceil(passage_num * correct_rate)
        pos_num = passage_num - neg_num - correct_num
        indexs = list(range(len(instance["positive"])))
        selected = random.sample(indexs, min(len(indexs), pos_num))
        docs = [instance["positive_wrong"][i] for i in selected]
        remain = [i for i in indexs if i not in selected]
        if correct_num > 0 and len(remain) > 0:
            docs += [instance["positive"][i] for i in random.sample(remain, min(len(remain), correct_num))]
        if neg_num > 0:
            docs += instance["negative"][:neg_num]
    else:
        if noise_rate == 1:
            neg_num = passage_num
            pos_num = 0
        else:
            if neg_num > len(instance["negative"]):
                neg_num = len(instance["negative"])
                pos_num = passage_num - neg_num
            elif pos_num > len(instance["positive"]):
                pos_num = len(instance["positive"])
                neg_num = passage_num - pos_num
        docs = instance["positive"][:pos_num] + instance["negative"][:neg_num]

    random.shuffle(docs)
    return query, ans, docs


def build_docs(instance, noise_rate, passage_num, filename, correct_rate=0.0, seed=2333):
    """RGB re-seeds with 2333 before every instance; we do the same so doc sets match the original scripts."""
    import copy
    random.seed(seed)
    return processdata(copy.deepcopy(instance), noise_rate, passage_num, filename, correct_rate)
