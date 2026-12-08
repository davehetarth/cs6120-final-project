# Group 4: Abhimanyu Bhasin, Jingqi Cao, Hetarth Siddharth Dave, Arvind Dharmesh Parekh
# What it does: writes the notes. Loads a note prompt from the prompts folder, fills in the
#   documents but never the question, removes Qwen3 thinking text, and saves every note so a
#   stopped run can continue where it left off.
# Output: note files in results/notes, written through run_summary.py.
# Pipeline: inference step, called by run_summary.py.

"""Writing the summary notes (Role A).

The summarizer only gets the documents, not the question - in the memory setting the
agent writes its note before it knows what will be asked.
Prompts are text files in prompts/ so new note formats don't need code changes.
"""
import hashlib
import json
import re
from pathlib import Path

from .data import ROOT

PROMPT_DIR = ROOT / "prompts"


class NoteFormat:
    # placeholders a prompt can use:
    #   {DOCS} all docs, {NUMBERED_DOCS} or {docs} docs labeled "Document 1:" etc,
    #   {DOC} one doc (prompt runs once per doc and the pieces get joined),
    #   {WORDS} word limit, {max_facts} line limit
    def __init__(self, name, prompt_dir=None):
        folder = Path(prompt_dir or PROMPT_DIR)
        path = folder / f"{name}.txt"
        if not path.exists():
            raise SystemExit(f"No prompt file for note_format '{name}': expected {path}")
        self.name = name
        self.prompt = path.read_text(encoding="utf-8").strip()

        if not any(p in self.prompt for p in ["{DOCS}", "{NUMBERED_DOCS}", "{docs}", "{DOC}"]):
            raise SystemExit(f"{path} must contain {{DOCS}}, {{NUMBERED_DOCS}}, {{docs}} or {{DOC}}")
        if "{query}" in self.prompt.lower():
            raise SystemExit(f"{path} uses {{QUERY}}: the note writer must not see the question")

        self.per_doc = "{DOC}" in self.prompt
        self.uses_facts = "{max_facts}" in self.prompt or "{MAX_FACTS}" in self.prompt

        # optional prompt for summarizing a note again (round 2)
        rpath = folder / f"{name}_resummary.txt"
        self.resummary = None
        if rpath.exists():
            self.resummary = rpath.read_text(encoding="utf-8").strip()
            if "{NOTE}" not in self.resummary:
                raise SystemExit(f"{rpath} must contain {{NOTE}}")

        # version = hash of the prompt text, so an edited prompt never mixes with old results
        self.version = hashlib.sha1(f"{self.prompt}\0{self.resummary}".encode("utf-8")).hexdigest()[:8]

    def fill(self, text, words, max_facts):
        text = text.replace("{WORDS}", str(words))
        if max_facts is not None:
            text = text.replace("{max_facts}", str(max_facts)).replace("{MAX_FACTS}", str(max_facts))
        return text

    def messages(self, docs, words, max_facts=None):
        numbered = "\n\n".join(f"Document {i}: {d}" for i, d in enumerate(docs, 1))
        text = self.fill(self.prompt, words, max_facts)
        text = text.replace("{NUMBERED_DOCS}", numbered).replace("{docs}", numbered)
        text = text.replace("{DOCS}", "\n\n".join(docs))
        return [{"role": "user", "content": text}]

    def doc_messages(self, doc, words, max_facts=None):
        text = self.fill(self.prompt, words, max_facts).replace("{DOC}", doc)
        return [{"role": "user", "content": text}]

    def resummary_messages(self, note, words):
        if self.resummary is None:
            raise SystemExit(f"rounds > 1 needs prompts/{self.name}_resummary.txt")
        text = self.resummary.replace("{WORDS}", str(words)).replace("{NOTE}", note)
        return [{"role": "user", "content": text}]


def per_doc_words(words, n_docs):
    # split the word budget evenly so the joined note has the same total size
    return max(1, round(words / max(1, n_docs)))


def clean(text):
    # qwen3 sometimes still writes <think> ... </think> even with thinking turned off
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    if "<think>" in text:  # ran out of tokens while thinking, cut it off
        text = text.split("<think>")[0]
        text = re.sub(r"(?i)\bassistant\s*$", "", text)
    return text.strip()


def word_count(text):
    return len(text.split())


def line_count(text):
    return len([line for line in text.splitlines() if line.strip()])


def docs_hash(docs):
    # short fingerprint of a document set, used to check notes match the baseline's docs
    return hashlib.sha1("\n".join(docs).encode("utf-8")).hexdigest()[:12]


def note_token_budget(words, max_facts=None):
    # about 2x the word limit (~1.3 tokens/word) so long notes show up instead of getting cut
    budget = int(words * 2.6) + 32
    if max_facts:
        budget = max(budget, max_facts * 60 + 32)  # ~60 tokens per fact line
    return budget


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    raw = path.read_text(encoding="utf-8")
    lines = raw.splitlines()
    rows = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            # a job killed while writing can leave a half line at the end - drop it and redo that item
            if i != len(lines) - 1:
                raise SystemExit(f"{path} line {i + 1} is damaged (not the last line). Ask before deleting anything.")
            print(f"  note: removed a half-written last line from {path.name}, that item will be redone")
            path.write_text("".join(l + "\n" for l in lines[:i]), encoding="utf-8")
            return rows
    if raw and not raw.endswith("\n"):
        with path.open("a", encoding="utf-8") as f:
            f.write("\n")
    return rows


class NoteCache:
    # saved notes, one jsonl file per summarizer + format + length + prompt version
    def __init__(self, path):
        self.path = Path(path)
        self.rows = {}
        for r in read_jsonl(self.path):
            self.rows[self.key(r["task"], r["qid"], r["noise_rate"], r["round"])] = r

    @staticmethod
    def key(task, qid, noise_rate, round_):
        return (task, int(qid), float(noise_rate), int(round_))

    def get(self, item, round_):
        r = self.rows.get(self.key(item["task"], item["qid"], item["noise_rate"], round_))
        if r is not None and r["docs_hash"] != item["docs_hash"]:
            raise RuntimeError(f"Cached note for {item['task']} q{item['qid']} noise={item['noise_rate']} "
                               f"was written from different documents. Delete {self.path} to rebuild it.")
        return r

    def add(self, rows):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                self.rows[self.key(r["task"], r["qid"], r["noise_rate"], r["round"])] = r


def make_note_row(item, round_, words, note, raw_outputs, fmt, summarizer, max_facts, doc_notes=None):
    pieces = [note] if doc_notes is None else doc_notes
    row = {
        "task": item["task"], "qid": item["qid"], "noise_rate": item["noise_rate"],
        "round": round_, "words_limit": words, "note": note,
        "note_words": word_count(note), "note_lines": line_count(note),
        "think_stripped": int(any(p != r.strip() for p, r in zip(pieces, raw_outputs))),
        "docs_hash": item["docs_hash"], "summarizer": summarizer,
        "note_format": fmt.name, "prompt_version": fmt.version,
    }
    if max_facts is not None:
        row["max_facts"] = max_facts
    if doc_notes is not None:
        row["doc_notes"] = doc_notes
    return row


def write_notes(model, items, words, rounds, batch_size, cache, fmt, summarizer_name, progress=None,
                max_facts=None):
    """Writes every note that isn't in the cache yet and saves after each batch.
    Round 1 summarizes the documents, round 2 summarizes the round 1 note."""
    made = 0
    for round_ in range(1, rounds + 1):
        todo = [it for it in items if cache.get(it, round_) is None]
        for i in range(0, len(todo), batch_size):
            batch = todo[i:i + batch_size]
            rows = []

            if round_ == 1 and fmt.per_doc:
                # one short note per document, then join them in order
                pieces = []
                for k, it in enumerate(batch):
                    w = per_doc_words(words, len(it["docs"]))
                    for doc in it["docs"]:
                        pieces.append((k, doc, w))
                outputs = []
                for j in range(0, len(pieces), batch_size):
                    chunk = pieces[j:j + batch_size]
                    msgs = [fmt.doc_messages(doc, w, max_facts) for _, doc, w in chunk]
                    budget = note_token_budget(max(w for _, _, w in chunk), max_facts)
                    outputs += model.generate_batch(msgs, max_new_tokens=budget)
                for k, it in enumerate(batch):
                    raw = [out for (kk, _, _), out in zip(pieces, outputs) if kk == k]
                    doc_notes = [clean(r) for r in raw]
                    note = "\n".join(n for n in doc_notes if n)
                    rows.append(make_note_row(it, round_, words, note, raw, fmt, summarizer_name, max_facts,
                                              doc_notes=doc_notes))
            else:
                if round_ == 1:
                    msgs = [fmt.messages(it["docs"], words, max_facts) for it in batch]
                else:
                    msgs = [fmt.resummary_messages(cache.get(it, round_ - 1)["note"], words) for it in batch]
                outputs = model.generate_batch(msgs, max_new_tokens=note_token_budget(words, max_facts))
                for it, text in zip(batch, outputs):
                    rows.append(make_note_row(it, round_, words, clean(text), [text], fmt, summarizer_name,
                                              max_facts))

            cache.add(rows)
            made += len(rows)
            if progress:
                progress(f"notes r{round_}", i + len(batch), len(todo))
    return made
