"""Score RGB answers and refusals; provide shared scoring functions.

Role C: Jingqi Cao
Group 4: Abhimanyu Bhasin, Jingqi Cao, Hetarth Siddharth Dave, Arvind Dharmesh Parekh
Output: Inventory and split-level CSV reports when run as a command.
Pipeline: Used after inference and imported by the paired evaluator.
"""
import argparse
import csv
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path

TASK = {"noise": "noise", "rejection": "noise", "integration": "int", "counterfactual": "fact"}
MODELS = ("qwen3-1.7b", "qwen3-4b", "qwen3-8b", "llama3.1-8b")
PHRASES = ("insufficient information", "not enough information", "i don't know",
           "i do not know", "i cannot answer", "i can't answer",
           "the provided documents do not contain enough information to answer the question")

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def load(path):
    s = path.read_text(encoding="utf-8-sig").strip()
    return json.loads(s) if s.startswith("[") else [json.loads(x) for x in s.splitlines() if x.strip()]

def save(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields.split())
        w.writeheader()
        w.writerows(rows)

def inputs(root):
    split = json.loads((root/"splits/split_30_70.json").read_text(encoding="utf-8-sig"))
    membership = {}
    for task, groups in split["tasks"].items():
        for subset, ids in groups.items():
            for q in ids:
                key = task, int(q)
                require(key not in membership, f"Duplicate split ID: {key}")
                membership[key] = subset
    knew = {}
    with (root/"results/knew_it.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = row["model"], row["task"], int(row["qid"])
            require(key not in knew and row["knew"] in ("0","1"), f"Invalid B row: {key}")
            knew[key] = int(row["knew"])
    expect = {(m,t,q) for m in MODELS for t,q in membership}
    require(set(knew)==expect, "B table keys do not match models x frozen task IDs")
    return split, membership, knew

def inventory(root, out):
    _, membership, knew = inputs(root)
    group = defaultdict(list)
    for (m,t,q), k in knew.items():
        if membership[t,q] == "tune":
            group[m,t].append(k)
    save(out, "split model task n knew didnt_know", (
        dict(split="tune", model=m, task=t, n=len(v), knew=sum(v), didnt_know=len(v)-sum(v))
        for (m,t),v in sorted(group.items())))

def match(text, gold):
    parts = gold if isinstance(gold, list) else [gold]
    require(parts, "Empty gold answer")
    flags = []
    for part in parts:
        aliases = part if isinstance(part,list) else [part]
        require(aliases and all(isinstance(a,str) and a.strip() for a in aliases), "Malformed gold answer")
        flags.append(any(a.lower() in text.lower() for a in aliases))
    return all(flags)

def refusal(text):
    s = " ".join(text.lower().replace("’", "'").split()).strip(" .!?:")
    s = re.sub(r"^(?:sorry|i'm sorry|i am sorry)[,.:! ]+", "", s)
    terminal = re.search(
        r"(?:^|[.!?:]\s+|\btherefore,?\s+|\bnot provided in the documents?,\s+)"
        r"i (?:cannot|can not|can't) answer the question because of "
        r"(?:the )?insufficient information in (?:the )?documents$", s)
    strict = s in PHRASES or bool(terminal)
    return strict, not strict and any(p in s for p in PHRASES)

def metrics(ability, text, gold, supported):
    refuse, ambiguous = refusal(text)
    hit = not refuse and match(text, gold)
    x = {}
    if ability in ("noise", "integration"):
        x["answer_accuracy"] = int(hit)
    elif ability == "rejection":
        x["correct_refusal_rate"] = int(refuse)
    else:
        detected = bool(re.search(r"\bfactual errors?\b", text.lower()))
        x["error_detection_rate"] = int(detected)
        x["corrected_and_detected_rate"] = int(detected and hit)
        x["correction_given_detection"] = int(hit) if detected else None
    if supported:
        x["false_refusal_rate"] = int(refuse)
    return x, ambiguous

def wilson(values):
    n=len(values); p=sum(values)/n; z=1.95996398454
    d=1+z*z/n; mid=(p+z*z/(2*n))/d
    h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return max(0,mid-h), min(1,mid+h)

def score(root, manifest, subset, out, partial=False):
    split, membership, knew = inputs(root)
    gold, byrun, rows, registry = {}, {}, [], []
    assigned = set()
    runs=json.loads(manifest.read_text(encoding="utf-8-sig"))
    require(isinstance(runs,list) and runs, "Manifest must list at least one run")
    for cfg in runs:
        m,a,c,setting=(cfg[k] for k in ("model","ability","condition","setting"))
        require(a in TASK and m in MODELS and c and setting and c!="closed_book", "Invalid run metadata")
        task=TASK[a]; key=m,a,setting,c
        require(key not in byrun, f"Duplicate run: {key}")
        if task not in gold:
            source=root/"third_party/RGB/data"/split["files"][task]
            rec=load(source)
            gold[task]={int(r["id"]):r["answer"] for r in rec}
            require(len(rec)==len(gold[task]) and set(gold[task])=={q for t,q in membership if t==task}, f"Gold IDs differ: {task}")
        expected={q for (t,q),s in membership.items() if t==task and s==subset and (task!="fact" or knew[m,t,q])}
        bucket={}; seen=set()
        file=root/cfg["file"]
        for line_no,r in enumerate(load(file),1):
            if "select" in cfg and not all(k in r and r[k]==v for k,v in cfg["select"].items()):
                continue
            q=int(r["qid"] if "qid" in r else r["id"])
            require((task,q) in membership, f"Unknown ID {task}/{q}")
            if q not in expected: continue
            source_key = file.resolve(),line_no
            require(source_key not in assigned, f"Input row registered twice; check selectors: {file} row {line_no}")
            assigned.add(source_key)
            require(q not in seen and r.get("model",m)==m and r.get("condition")!="closed_book", f"Duplicate ID, model mismatch or closed-book input: {file} {q}")
            require(r.get("task",task) in (task,a),f"Row task mismatch: {file} {q}")
            seen.add(q)
            pred=r.get("prediction", r.get("answer"))
            require(isinstance(pred,str) and pred.strip(), f"Missing/non-text model output: {file} {q}")
            supported=r.get("answerable_in_original",cfg.get("answerable_in_original",{"noise":True,"integration":True,"rejection":False}.get(a)))
            require(type(supported) is bool and (a=="counterfactual" or supported==(a!="rejection")), f"Verify original evidence condition: {file} {q}")
            values, review=metrics(a,pred,gold[task][q],supported)
            bucket[q]=(knew[m,task,q],values,supported)
            rows.append(dict(model=m,ability=a,setting=setting,condition=c,qid=q,knew=knew[m,task,q],answer=pred,
                             gold=json.dumps(gold[task][q],ensure_ascii=False),answerable=int(supported),review_mixed_refusal=int(review),metrics=json.dumps(values)))
        require(seen or not expected,f"No matching rows: {key}")
        require(partial or seen==expected, f"Incomplete: {key}: {len(seen)}/{len(expected)}; --partial only for tune pilots")
        byrun[key]=bucket
        registry.append(dict(split=subset,model=m,ability=a,setting=setting,condition=c,file=cfg["file"],selector=json.dumps(cfg.get("select",{})),seen=len(seen),expected=len(expected)))
    stats=[]; diffs=[]
    for (m,a,setting,c),bucket in sorted(byrun.items()):
        names=sorted({metric for _,vv,_ in bucket.values() for metric in vv})
        for stratum in ("all","knew","didnt_know"):
            for metric in names:
                def select(b):
                    return {q:v[metric] for q,(k,v,_) in b.items() if v.get(metric) is not None
                            and (stratum=="all" or k==int(stratum=="knew"))}
                ys=select(bucket); v=list(ys.values())
                h=dict(split=subset,model=m,ability=a,setting=setting,condition=c,stratum=stratum,metric=metric)
                lo,hi=wilson(v) if v else ("","")
                stats.append(dict(**h,n=len(v),events=sum(v),rate=sum(v)/len(v) if v else "",lo95=lo,hi95=hi))
                base=byrun.get((m,a,setting,"original"))
                if base is None or c=="original" or metric=="correction_given_detection": continue
                xs=select(base); ids=sorted(ys.keys() & xs.keys())
                require(all(bucket[q][2]==base[q][2] for q in bucket.keys() & base.keys()), "Original evidence labels disagree across runs")
                if not ids: continue
                delta=[ys[q]-xs[q] for q in ids]
                rng=random.Random(6120); n=len(delta)
                boots=sorted(sum(rng.choices(delta,k=n))/n for _ in range(2000))
                diffs.append(dict(**h,n_pairs=n,original_rate=sum(xs[q] for q in ids)/n,condition_rate=sum(ys[q] for q in ids)/n,
                                  change=sum(delta)/n,lo95=boots[49],hi95=boots[1949]))
    save(out/"run_log.csv","split model ability setting condition file selector seen expected",registry)
    save(out/"questions.csv","model ability setting condition qid knew answer gold answerable review_mixed_refusal metrics",rows)
    save(out/"rates.csv","split model ability setting condition stratum metric n events rate lo95 hi95",stats)
    save(out/"paired_changes.csv","split model ability setting condition stratum metric n_pairs original_rate condition_rate change lo95 hi95",diffs)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("."),help="team repository root")
    sub=p.add_subparsers(dest="cmd",required=True)
    sub.add_parser("inventory")
    s=sub.add_parser("score")
    s.add_argument("manifest",type=Path)
    s.add_argument("--split",choices=["tune","test"],default="tune")
    s.add_argument("--partial",action="store_true")
    args=p.parse_args(); root=args.root.resolve()
    if args.cmd=="inventory":
        target=root/"Script_Role_C/outputs/tune_inventory.csv"
        inventory(root,target)
    else:
        require(not (args.partial and args.split=="test"),"Partial final reporting is disabled")
        target=root/"Script_Role_C/outputs"/(args.split+("_pilot" if args.partial else ""))
        score(root,args.manifest,args.split,target,args.partial)
    print("Wrote:",target)
