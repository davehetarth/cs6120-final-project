# Group 4: Abhimanyu Bhasin, Jingqi Cao, Hetarth Siddharth Dave, Arvind Dharmesh Parekh
# What it does: closed book check. Asks a model every RGB question with no documents and marks
#   whether it answered correctly by RGB's match rule, then builds the knew it table for all models.
# Output: one jsonl file per model and task in results, named model_closedbook_task.jsonl, and
#   results/knew_it.csv with the columns task, qid, model and knew.
# Pipeline: second step, after the split. knew_it.csv is used by the scoring in Script_Role_C
#   and by ragmem/paper_numbers.py to split results into known and unknown questions.

"""Closed-book check: ask each model every RGB question with NO documents.

Writes one JSONL row per question (shared team format) and builds the
"knew it" table used to split all results.

Usage (Colab T4):
  python closed_book.py run   --model qwen3-4b --rgb-dir third_party/RGB/data
  python closed_book.py table --out results/knew_it.csv
"""
import argparse
import csv
import json
from pathlib import Path

from make_split import TASK_FILES, load_rgb

MODELS = {
    "qwen3-1.7b": "Qwen/Qwen3-1.7B",
    "qwen3-4b": "Qwen/Qwen3-4B",
    "qwen3-8b": "Qwen/Qwen3-8B",
    "llama3.1-8b": "meta-llama/Llama-3.1-8B-Instruct",
}
# Frozen prompt: agree on it with the team, then never change it.
PROMPT = "Answer the following question in a short phrase.\nQuestion: {query}\nAnswer:"
RESULTS = Path("results")


def check_answer(prediction, ground_truth):
    """Port of RGB's checkanswer. DIFF THIS against third_party/RGB/evalue.py.
    A nested list = alternatives for one part (any may match);
    every part must match for the answer to count as correct."""
    prediction = prediction.lower()
    if not isinstance(ground_truth, list):
        ground_truth = [ground_truth]
    labels = []
    for inst in ground_truth:
        if isinstance(inst, list):
            labels.append(int(any(a.lower() in prediction for a in inst)))
        else:
            labels.append(int(inst.lower() in prediction))
    return int(0 not in labels)


def load_model(hf_id, four_bit):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(hf_id, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kwargs = {"device_map": "auto", "torch_dtype": torch.float16}  # T4 has no bf16
    if four_bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
    return tok, AutoModelForCausalLM.from_pretrained(hf_id, **kwargs).eval()


def generate(tok, model, queries, max_new_tokens=48):
    import torch

    texts = [tok.apply_chat_template(
        [{"role": "user", "content": PROMPT.format(query=q)}],
        tokenize=False, add_generation_prompt=True,
        enable_thinking=False)  # Qwen3; ignored by Llama's template
        for q in queries]
    enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id)
    return [tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            for o in out]


def run(args):
    hf_id = MODELS[args.model]
    four_bit = args.load_4bit or args.model.endswith("8b")
    tok, model = load_model(hf_id, four_bit)
    RESULTS.mkdir(exist_ok=True)
    for task, fname in TASK_FILES.items():
        path = RESULTS / f"{args.model}_closedbook_{task}.jsonl"
        done = set()
        if path.exists():  # resumable: skip questions already saved
            done = {json.loads(l)["qid"] for l in path.read_text().splitlines() if l}
        todo = [q for q in load_rgb(Path(args.rgb_dir) / fname) if int(q["id"]) not in done]
        print(f"{args.model} {task}: {len(todo)} to run")
        with path.open("a", encoding="utf-8") as f:
            for i in range(0, len(todo), args.batch_size):
                batch = todo[i:i + args.batch_size]
                answers = generate(tok, model, [q["query"] for q in batch])
                for q, ans in zip(batch, answers):
                    row = {"qid": int(q["id"]), "task": task, "model": args.model,
                           "condition": "closed_book", "note": None, "answer": ans,
                           "label": check_answer(ans, q["answer"])}
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()  # save after every batch, so a disconnect loses little


def table(args):
    rows = []
    for path in sorted(RESULTS.glob("*_closedbook_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line:
                r = json.loads(line)
                rows.append({"task": r["task"], "qid": r["qid"], "model": r["model"],
                             "knew": r["label"]})
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task", "qid", "model", "knew"])
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["model"], r["task"], r["qid"])))
    summary = {}
    for r in rows:
        s = summary.setdefault((r["model"], r["task"]), [0, 0])
        s[0] += r["knew"]
        s[1] += 1
    print(f"{'model':12s} {'task':6s} knew/total")
    for (m, t), (k, n) in sorted(summary.items()):
        print(f"{m:12s} {t:6s} {k}/{n} ({100 * k / n:.1f}%)")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", choices=MODELS, required=True)
    r.add_argument("--rgb-dir", default="third_party/RGB/data")
    r.add_argument("--batch-size", type=int, default=8)
    r.add_argument("--load-4bit", action="store_true")
    t = sub.add_parser("table")
    t.add_argument("--out", default="results/knew_it.csv")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else table(a)
