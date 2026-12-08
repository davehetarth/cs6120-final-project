"""Compare the two models on summary-only tuning runs.

Role C: Jingqi Cao
Group 4: Abhimanyu Bhasin, Jingqi Cao, Hetarth Siddharth Dave, Arvind Dharmesh Parekh
Output: Tune-only rates, paired model differences and refusal review CSVs.
Pipeline: Exploratory analysis before the held-out evaluation.
"""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from score import inputs, load, refusal, require, save, wilson
import random

TASK = {"noise":"noise", "rejection":"noise", "integration":"int", "counterfactual":"fact"}
LEVELS = {"noise":[0,.2,.4,.6,.8], "rejection":[1], "integration":[0,.2,.4], "counterfactual":[0]}

def report(root, files, out):
    _, membership, knew = inputs(root)
    sets, rates, diffs, audit, checks = {}, [], [], [], []
    for path in files:
        rows=load(path)
        models={r["model"] for r in rows}
        require(len(models)==1,"Mixed models")
        m=models.pop()
        require(m not in sets,"Duplicate model run")
        groups=defaultdict(dict)
        for r in rows:
            a,noise,q=r["task"],r["noise_rate"],r["qid"]
            require(r["split"]=="tune" and r["condition"]=="len80" and r["length"]==80 and r["round"]==1 and r["note_format"]=="plain","Unexpected input condition")
            require(r["note"].strip() and r["answer"].strip() and membership[TASK[a],q]=="tune","Invalid tune row")
            bucket=groups[a,noise]
            require(q not in bucket,"Duplicate within a condition")
            s,mixed=refusal(r["answer"])
            r=dict(r,strict=int(s),knew=knew[m,TASK[a],q])
            bucket[q]=r
            if mixed or not (r["strict"]==r["refused"]==r["refused_loose"]):
                audit.append(dict(model=m,task=a,noise=noise,qid=q,role_c_strict=r["strict"],source_strict=r["refused"],source_loose=r["refused_loose"],answer=r["answer"],human_label="",reason=""))
        require(set(groups)=={(a,n) for a in LEVELS for n in LEVELS[a]},"Missing or unexpected conditions")
        for (a,n),bucket in groups.items():
            require(set(bucket)=={q for (t,q),s in membership.items() if t==TASK[a] and s=="tune"},"Incomplete coverage")
            for stratum in ("all","knew","didnt_know"):
                rr=[r for r in bucket.values() if (a!="counterfactual" or r["knew"]) and (stratum=="all" or r["knew"]==int(stratum=="knew"))]
                metrics={"answer_accuracy_source":lambda r:r["correct"],"false_refusal_strict":lambda r:r["strict"]} if a in ("noise","integration") else (
                    {"correct_refusal_strict":lambda r:r["strict"]} if a=="rejection" else
                    {"detected_source":lambda r:r["factlabel"],"detected_and_correct_source":lambda r:int(r["factlabel"] and r["correct"])})
                for name,fn in metrics.items():
                    vals=[fn(r) for r in rr]
                    lo,hi=wilson(vals) if vals else ("","")
                    rates.append(dict(model=m,task=a,noise=n,stratum=stratum,metric=name,events=sum(vals),n=len(vals),rate=sum(vals)/len(vals) if vals else "",lo95=lo,hi95=hi))
        checks.append(dict(model=m,records=len(rows),source_strict=sum(r["refused"] for r in rows),role_c_strict=sum(r["strict"] for g in groups.values() for r in g.values()),strict_disagreements=sum(r["strict"]!=r["refused"] for g in groups.values() for r in g.values()),source_loose=sum(r["refused_loose"] for r in rows)))
        sets[m]=groups
    g4,g8=sets["qwen3-4b"],sets["qwen3-8b"]
    for (a,n),left in sorted(g4.items()):
        right=g8[a,n]
        require(left.keys()==right.keys(),"Unpaired IDs")
        ids=sorted(left)
        if a=="counterfactual":
            ids=[q for q in ids if left[q]["knew"] and right[q]["knew"]]
        for metric in (["strict"] if a=="rejection" else ["factlabel"] if a=="counterfactual" else ["correct","strict"]):
            if not ids: continue
            vals=[right[q][metric]-left[q][metric] for q in ids]
            rng=random.Random(6120); k=len(ids)
            boots=sorted(sum(rng.choices(vals,k=k))/k for _ in range(2000))
            diffs.append(dict(task=a,noise=n,metric=metric,n_pairs=k,only_4b_positive=vals.count(-1),only_8b_positive=vals.count(1),delta_8b_minus_4b=sum(vals)/k,lo95=boots[49],hi95=boots[1949]))
    save(out/"summary_rates.csv","model task noise stratum metric events n rate lo95 hi95",rates)
    save(out/"paired_models.csv","task noise metric n_pairs only_4b_positive only_8b_positive delta_8b_minus_4b lo95 hi95",diffs)
    save(out/"refusal_checks.csv","model records source_strict role_c_strict strict_disagreements source_loose",checks)
    save(out/"refusal_review.csv","model task noise qid role_c_strict source_strict source_loose answer human_label reason",audit)

if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("files",type=Path,nargs=2); p.add_argument("--root",type=Path,default=Path("."))
    p.add_argument("--out",type=Path,default=Path("Script_Role_C/outputs/summary_tune"))
    args=p.parse_args(); report(args.root,args.files,args.out)
