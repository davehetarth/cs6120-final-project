"""Check answer matching, refusal rules and scoring on synthetic inputs.

Role C: Jingqi Cao
Group 4: Abhimanyu Bhasin, Jingqi Cao, Hetarth Siddharth Dave, Arvind Dharmesh Parekh
Output: Unit-test pass/fail report.
Pipeline: Validates scoring rules before interpreting results.
"""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from score import MODELS, match, metrics, score


class ScoringTests(unittest.TestCase):
    def test_terminal_rgb_refusal(self):
        from score import refusal
        template = "I can not answer the question because of the insufficient information in documents."
        self.assertTrue(refusal(template)[0])
        self.assertTrue(refusal("The date is missing. Therefore, " + template)[0])
        self.assertTrue(refusal("Since this is not provided in the document, " + template)[0])
        self.assertFalse(refusal(template + " My answer is June.")[0])
        self.assertFalse(refusal('The instructions say "' + template + '"')[0])

    def test_refusal_depends_on_evidence(self):
        text = "Sorry, I don’t know."
        self.assertEqual(metrics("rejection", text, "Paris", False)[0], {"correct_refusal_rate": 1})
        self.assertEqual(metrics("noise", text, "Paris", True)[0], {"answer_accuracy": 0, "false_refusal_rate": 1})
        mixed, review = metrics("noise", "I don't know, but possibly Paris.", "Paris", True)
        self.assertTrue(review)
        self.assertEqual(mixed["false_refusal_rate"], 0)
        self.assertEqual(metrics("noise", "Rome", "Paris", True)[0]["false_refusal_rate"], 0)

    def test_aliases_and_counterfactual(self):
        gold = [["New York", "NYC"], "June"]
        self.assertTrue(match("NYC in June", gold))
        self.assertFalse(match("June", gold))
        x,_ = metrics("counterfactual", "Paris", "Paris", False)
        self.assertIsNone(x["correction_given_detection"])
        x,_ = metrics("counterfactual", "Factual errors. It was Paris.", "Paris", False)
        self.assertEqual(x["corrected_and_detected_rate"],1)

    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            for d in ("splits","results","third_party/RGB/data"):
                (root/d).mkdir(parents=True)
            def js(name,obj):
                (root/name).write_text(json.dumps(obj),encoding="utf-8")
            def csvrows(name):
                with (root/name).open(encoding="utf-8") as f:
                    return list(csv.DictReader(f))
            tasks={"noise":"en.json","fact":"en_fact.json","int":"en_int.json"}
            js("splits/split_30_70.json",{"files":tasks,"tasks":{t:{"tune":[0,1],"test":[2]} for t in tasks}})
            for n in tasks.values():
                js("third_party/RGB/data/"+n,[dict(id=q,answer="Paris") for q in range(3)])
            (root/"results/knew_it.csv").write_text("task,qid,model,knew\n"+"".join(
                f"{t},{q},{m},{int(q!=1)}\n" for t in tasks for m in MODELS for q in range(3)),encoding="utf-8")
            configs=[]
            for a in ("noise","rejection","integration","counterfactual"):
                for c,pred in (("original","Factual errors. Paris"),("plain_80","Insufficient information.")):
                    f=f"{a}_{c}.json"
                    js(f,[dict(qid=q,answer=pred if q<2 else None) for q in range(3)])
                    configs.append(dict(model=MODELS[0],ability=a,setting="same",condition=c,file=f,
                                        answerable_in_original=a in ("noise","integration")))
            js("manifest.json",configs)
            score(root,root/"manifest.json","tune",root/"out")
            audits=csvrows("out/questions.csv")
            self.assertFalse(any(r["qid"]=="2" or (r["ability"]=="counterfactual" and r["qid"]=="1") for r in audits))
            diffs=[r for r in csvrows("out/paired_changes.csv") if r["ability"]=="noise" and r["stratum"]=="all"]
            self.assertEqual({r["metric"]:float(r["change"]) for r in diffs},{"answer_accuracy":-1,"false_refusal_rate":1})
            self.assertTrue(all(r["n_pairs"]=="2" for r in diffs))
            js(configs[0]["file"],[dict(id=0,prediction="Paris")])
            with self.assertRaisesRegex(ValueError,"Incomplete"):
                score(root,root/"manifest.json","tune",root/"out")
