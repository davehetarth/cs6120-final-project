# Group 4: Abhimanyu Bhasin, Jingqi Cao, Hetarth Siddharth Dave, Arvind Dharmesh Parekh
# What it does: the hedge word list, such as reportedly, expected to and plans to, and helpers
#   that find hedges in a text and in the words around an answer.
# Output: none, this is a helper.
# Pipeline: used by hedge_survival.py in the hedge analysis.

"""Hedge word list and helpers (Role D)."""
import re

# Left out on purpose: will, would, if, about, said (too common in news).
HEDGES = {
    "uncertain": [
        r"reportedly", r"allegedly", r"alleged", r"rumou?red", r"rumou?rs?",
        r"speculat\w*", r"unconfirmed", r"likely", r"unlikely", r"possibly",
        r"probably", r"perhaps", r"might", r"could", r"appears? to", r"seems?",
        r"believed", r"thought to", r"tipped", r"leak(?:s|ed)?", r"unclear",
        r"tentative(?:ly)?",
    ],
    "planned": [
        r"expect(?:s|ed)?", r"plans? to", r"planned", r"set to",
        r"scheduled to", r"aims? to", r"intends? to", r"not yet", r"pending",
    ],
    "approximate": [r"estimated", r"approximately", r"roughly"],
    "attribution": [r"according to", r"sources? (?:say|said|told)", r"claim(?:s|ed)?",
                    r"reported(?: that)?"],
}
# Lowercase only, so "May" the month (~1,000 times in RGB) doesn't match.
_MODAL_MAY = re.compile(r"\bmay\b")

_PATTERNS = [
    (cat, p, re.compile(rf"\b{p}\b", re.IGNORECASE))
    for cat, pats in HEDGES.items() for p in pats
]


def find_hedges(text):
    found = [(cat, p, m.group(0).lower())
             for cat, p, rx in _PATTERNS for m in rx.finditer(text)]
    found += [("uncertain", "may", "may") for _ in _MODAL_MAY.finditer(text)]
    return found


def is_hedged(text):
    return bool(find_hedges(text))


def answer_strings(answer):
    if isinstance(answer, str):
        return [answer]
    out = []
    for a in answer:
        out += answer_strings(a)
    return out


def answer_contexts(text, answer, window=10):
    # A word window, not the sentence: RGB snippets often run 80+ words per
    # "sentence", so any hedge in it would wrongly count.
    lower = text.lower()
    contexts = []
    for alt in {a.lower() for a in answer_strings(answer) if a.strip()}:
        start = lower.find(alt)
        while start != -1:
            end = start + len(alt)
            before = text[:start].split()[-window:]
            after = text[end:].split()[:window]
            contexts.append(" ".join(before + [text[start:end]] + after))
            start = lower.find(alt, end)
    return contexts
