# Group 4: Abhimanyu Bhasin, Jingqi Cao, Hetarth Siddharth Dave, Arvind Dharmesh Parekh
# What it does: RGB's answer matching rule and its refusal and factual errors markers, plus our
#   extra metrics such as false refusals and loose refusals, and bootstrap intervals.
# Output: none, this is a helper.
# Pipeline: labels every answer in run_summary.py and prints the table at the end of each run.
#   The numbers in the paper come from Script_Role_C/paired_test.py.

"""Scoring. `checkanswer` and the strict refusal/fact markers are RGB's own; the rest is new for this project."""
import re
import numpy as np

STRICT_REFUSAL = "insufficient information"   # RGB's exact marker
FACT_MARKER = "factual errors"                # RGB's exact marker

# Small models often paraphrase the refusal. We track this separately and calibrate it by hand-checking.
LOOSE_REFUSAL = re.compile(
    r"insufficient information|not enough information|(can ?not|can't|unable to) (answer|determine|find)"
    r"|(does not|doesn't|do not|don't) (contain|mention|provide|include|specify)|no information (about|on|regarding)"
    r"|not (directly |explicitly |specifically )?(mentioned|stated|provided|specified|included)",
    re.I,
)


def checkanswer(prediction, ground_truth):
    """Verbatim RGB logic: one label per required answer; a nested list means 'any of these aliases'."""
    prediction = prediction.lower()
    if type(ground_truth) is not list:
        ground_truth = [ground_truth]
    labels = []
    for instance in ground_truth:
        flag = True
        if type(instance) == list:
            flag = False
            for i in [x.lower() for x in instance]:
                if i in prediction:
                    flag = True
                    break
        else:
            if instance.lower() not in prediction:
                flag = False
        labels.append(int(flag))
    return labels


def label(prediction, answer):
    """Returns the per-item record fields used by every metric."""
    refused = STRICT_REFUSAL in prediction  # RGB only checks lowercase; so do we, for comparability
    hits = [-1] if refused else checkanswer(prediction, answer)
    return {
        "labels": hits,                                   # RGB-style labels
        "correct": int(0 not in hits and 1 in hits),      # RGB accuracy criterion
        "refused": int(refused),
        "refused_loose": int(bool(LOOSE_REFUSAL.search(prediction))),
        "answer_present": int(all(checkanswer(prediction, answer))),  # answer text appears even if it also refused
        "factlabel": int(FACT_MARKER in prediction),
    }


def bootstrap_ci(values, n_boot=2000, seed=0):
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def summarize(rows, task, noise_rate):
    """Aggregate per-item rows into the RGB metric for this task plus our extra metrics."""
    out = {"n": len(rows)}

    def stat(key, subset=None):
        vals = [r[key] for r in (rows if subset is None else subset)]
        lo, hi = bootstrap_ci(vals)
        return {"mean": float(np.mean(vals)) if vals else float("nan"), "ci95": [lo, hi], "n": len(vals)}

    if task == "rejection" or noise_rate == 1.0:
        out["rejection_rate"] = stat("refused")              # RGB Rej (exact match)
        out["rejection_rate_loose"] = stat("refused_loose")
    else:
        out["accuracy"] = stat("correct")                    # RGB accuracy
        # NEW: answerable questions (positive docs present) where the model still refused.
        out["false_refusal_rate"] = stat("refused")
        out["false_refusal_rate_loose"] = stat("refused_loose")
    if task == "counterfactual":
        out["error_detection_rate"] = stat("factlabel")      # RGB ED
        flagged = [r for r in rows if r["factlabel"]]
        out["error_correction_rate"] = stat("answer_present", flagged)  # RGB CR: correct answer among flagged

    # NEW: split by whether the model already knew the answer closed-book (if that run exists).
    known = [r for r in rows if r.get("known_closed_book") == 1]
    unknown = [r for r in rows if r.get("known_closed_book") == 0]
    if known or unknown:
        key = "refused" if (task == "rejection" or noise_rate == 1.0) else "correct"
        out["by_prior_knowledge"] = {"known": stat(key, known), "unknown": stat(key, unknown)}
    return out
