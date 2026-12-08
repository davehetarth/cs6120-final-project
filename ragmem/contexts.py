# Group 4: Abhimanyu Bhasin, Jingqi Cao, Hetarth Siddharth Dave, Arvind Dharmesh Parekh
# What it does: builds the answer prompt from RGB's system prompt and instruction, and decides
#   what the answering model reads: the original documents, the note, or nothing.
# Output: none, this is a helper.
# Pipeline: used by run_summary.py when answering.

"""What the answering model gets to read. This is the knob the project varies.

- original : RGB's sampled documents, unchanged (the RGB baseline)
- none     : no documents at all (closed-book / "does it already know?" check)
- summary  : a note written from the documents by a summarizer model (notes.py, run_summary.py)
- notes    : TODO week 3 -- the source-and-maybe structured note format

To add a condition: write a function (query, docs) -> list[str] and register it in CONDITIONS.
Returning an empty list means closed-book.
"""
import yaml

from .data import ROOT

_PROMPTS = yaml.safe_load(open(ROOT / "third_party" / "RGB" / "config" / "instruction.yaml", encoding="utf-8"))["en"]
SYSTEM = _PROMPTS["system"]
INSTRUCTION = _PROMPTS["instruction"]
CLOSED_BOOK = "Answer the following question concisely.\n\nQuestion:\n{QUERY}"


def original(query, docs):
    return docs


def none(query, docs):
    return []


def summary(query, docs):
    # docs here is [note]; the note comes from notes.py and was written without the question
    return docs


CONDITIONS = {"original": original, "none": none, "summary": summary}


def build_messages(query, context_docs):
    """Same prompt as RGB's evalue.py. Closed-book uses a plain prompt with no RGB system message."""
    if not context_docs:
        return [{"role": "user", "content": CLOSED_BOOK.format(QUERY=query)}]
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": INSTRUCTION.format(QUERY=query, DOCS="\n".join(context_docs))},
    ]
