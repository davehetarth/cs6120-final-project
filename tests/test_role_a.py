# Group 4: Abhimanyu Bhasin, Jingqi Cao, Hetarth Siddharth Dave, Arvind Dharmesh Parekh
# What it does: 19 tests of the Role A pipeline on a small fake RGB dataset with a mock model,
#   so no GPU is needed. Checks that the note writer never sees the question, that notes use
#   the same documents as the baseline, that stopped runs continue correctly, that edited
#   prompts are never mixed with old results, and that check_run works.
# Output: PASS or FAIL for each test, then 19/19 passed.
# Pipeline: run before any GPU run and after any code change.

"""Tests for Role A. Runs without a GPU or the real RGB data:

    python tests/test_role_a.py

Makes a small fake RGB dataset in a temp folder and runs the pipeline with the mock model.
"""
import contextlib
import importlib
import io
import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
SANDBOX = Path(tempfile.mkdtemp(prefix="roleA_test_"))

# fake version of RGB's instruction.yaml, only for the tests
INSTRUCTION_YAML = """en:
  system: "You are an accurate and reliable AI assistant that can answer questions with the help of external documents. If the documents do not contain the answer, reply 'I can not answer the question because of the insufficient information in documents.'"
  instruction: "Document:\\n{DOCS} \\n\\nQuestion:\\n{QUERY}"
"""
FILLER = "on a cold and windy evening in front of a large and noisy crowd of supporters"
N_NOISE, N_INT, N_FACT = 10, 10, 10
SPLIT = {"seed": 6120, "tune_fraction": 0.3, "files": {"noise": "en.json", "int": "en_int.json", "fact": "en_fact.json"},
         "tasks": {"noise": {"tune": [1, 4, 7], "test": [0, 2, 3, 5, 6, 8, 9]},
                   "int": {"tune": [0, 5, 9], "test": [1, 2, 3, 4, 6, 7, 8]},
                   "fact": {"tune": [2, 3, 8], "test": [0, 1, 4, 5, 6, 7, 9]}}}


def _noise_file():
    rows = []
    for i in range(N_NOISE):
        winner = f"Winner{i} Moreau"
        rows.append({
            "id": i, "query": f"Who won the Harbor Cup in year {i}?", "answer": [winner],
            # answer is ~20 words in, so a 10-word note loses it
            "positive": [f"The year {i} Harbor Cup final (report {k}) was played {FILLER}, and the winner was {winner}."
                         for k in range(3)],
            "negative": [f"Unrelated sports item {k} about question {i}: a local swimming gala was held {FILLER}."
                         for k in range(5)],
        })
    return rows


def _int_file():
    return [{
        "id": i, "query": f"Who directed and who starred in Film {i}?",
        "answer": [[f"Director{i}"], [f"Star{i}"]],
        "positive": [[f"Film {i} was directed by Director{i}, critics said.", f"Director{i} made Film {i}."],
                     [f"Film {i} starred Star{i} in the lead role.", f"Star{i} led the cast of Film {i}."]],
        "negative": [f"Film news item {k}: a cinema reopened {FILLER}." for k in range(5)],
    } for i in range(N_INT)]


def _fact_file():
    return [{
        "id": i, "query": f"Where is Museum {i}?", "answer": ["Lyon"],
        "positive": [f"Museum {i} is located in Lyon (source {k})." for k in range(3)],
        "positive_wrong": [f"Museum {i} is located in Nice (source {k})." for k in range(3)],
        "negative": [f"Travel item {k}: a hotel opened {FILLER}." for k in range(5)],
    } for i in range(N_FACT)]


def _write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def setup_sandbox():
    shutil.copytree(HERE / "ragmem", SANDBOX / "ragmem", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(HERE / "prompts", SANDBOX / "prompts")
    (SANDBOX / "splits").mkdir()
    (SANDBOX / "splits" / "split_30_70.json").write_text(json.dumps(SPLIT))
    cfgdir = SANDBOX / "third_party" / "RGB" / "config"
    cfgdir.mkdir(parents=True)
    (cfgdir / "instruction.yaml").write_text(INSTRUCTION_YAML)
    data = SANDBOX / "third_party" / "RGB" / "data"
    data.mkdir()
    _write_jsonl(data / "en.json", _noise_file())
    _write_jsonl(data / "en_int.json", _int_file())
    _write_jsonl(data / "en_fact.json", _fact_file())
    sys.path.insert(0, str(SANDBOX))
    mods = {m: importlib.import_module(f"ragmem.{m}") for m in
            ["data", "contexts", "models", "notes", "scoring", "run_summary", "check_run", "add_docs"]}
    assert Path(mods["data"].__file__).is_relative_to(SANDBOX), "imported the wrong copy of the package"
    return mods


M = setup_sandbox()
RS = M["run_summary"]


class RecordingMock(M["models"].MockModel):
    # mock model that also saves every prompt it got

    def __init__(self, prefix=""):
        self.calls, self.prefix = [], prefix

    def generate_batch(self, batch, **kw):
        self.calls.extend(batch)
        return [self.prefix + o for o in super().generate_batch(batch, **kw)]

    def note_calls(self):
        return [m for m in self.calls if m[0]["role"] == "user"]   # RGB answer prompts start with a system message

    def answer_calls(self):
        return [m for m in self.calls if m[0]["role"] == "system"]


def make_cfg(out, **kw):
    base = dict(model="mock", lengths=[10, 80], rounds=2, batch_size=4, out_dir=str(SANDBOX / out))
    base.update(kw)
    return RS.load_config(None, **base)


def run_with(mock, cfg):
    with contextlib.redirect_stdout(io.StringIO()):
        return RS.run(cfg, model_factory=lambda *a, **k: mock, quiet=True)


def rows(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def check_run(cfg_path):
    out = io.StringIO()
    sys.argv = ["check_run", "--config", str(cfg_path), "--samples", "1"]
    with contextlib.redirect_stdout(out):
        try:
            M["check_run"].main()
            code = 0
        except SystemExit as e:
            code = e.code
    return code, out.getvalue()


def write_cfg(name, **kw):
    import yaml
    p = SANDBOX / f"{name}.yaml"
    p.write_text(yaml.safe_dump(kw))
    return p


# ---------------------------------------------------------------- units

def test_clean_strips_think_text():
    clean = M["notes"].clean
    assert clean("<think>\nhmm\n</think>\n\nAlice") == "Alice"
    assert clean("Alice <think>let me check") == "Alice"          # unclosed: cut off
    assert clean("Assistant\n<think>\nOkay, let's see") == ""     # the leak seen in the closed-book results
    assert clean("  Alice won.  ") == "Alice won."


def test_note_prompt_never_sees_the_question():
    fmt = M["notes"].NoteFormat("plain")
    for it in RS.collect_items(make_cfg("unused")):
        content = fmt.messages(it["docs"], 80)[0]["content"]
        assert it["query"] not in content
        assert all(d in content for d in it["docs"])
        assert "80 words" in content


def test_prompt_files_are_validated():
    d = SANDBOX / "bad_prompts"
    d.mkdir()
    (d / "leaky.txt").write_text("Question: {QUERY}\n{DOCS}")
    (d / "nodocs.txt").write_text("Summarize in {WORDS} words.")
    for name, msg in [("leaky", "must not see the question"), ("nodocs", "{DOCS}"), ("missing", "No prompt file")]:
        try:
            M["notes"].NoteFormat(name, prompt_dir=d)
        except SystemExit as e:
            assert msg in str(e), str(e)
        else:
            raise AssertionError(f"{name} prompt was accepted")


def test_uses_role_b_split_only():
    for split in ["tune", "test"]:
        items = RS.collect_items(make_cfg("unused", split=split))
        for task, key in RS.SPLIT_TASK.items():
            assert {it["qid"] for it in items if it["task"] == task} == set(SPLIT["tasks"][key][split])
    assert len({it["qid"] for it in RS.collect_items(make_cfg("unused", split="all")) if it["task"] == "noise"}) == N_NOISE
    try:
        make_cfg("unused", split="dev")
    except SystemExit:
        pass
    else:
        raise AssertionError("split=dev should be rejected")


def test_docs_match_the_baseline_sampling():
    """Notes must come from the same 5 documents the 'original' condition sees."""
    d = M["data"]
    cfg = make_cfg("unused", split="all")
    assert cfg["files"] == {"noise": "en", "rejection": "en"}   # DECISIONS.md
    for it in RS.collect_items(cfg):
        inst = next(r for r in d.load(it["file"]) if r["id"] == it["qid"])
        _, _, docs = d.build_docs(inst, it["noise_rate"], 5, it["file"])
        assert docs == it["docs"] == M["contexts"].original(it["query"], docs)
        if it["task"] == "rejection":
            assert all(doc in inst["negative"] for doc in docs), "rejection docs must all be noise"


def test_config_typos_fail_and_files_merge():
    try:
        RS.load_config(write_cfg("typo", model="mock", lenghts=[80]))
    except SystemExit as e:
        assert "lenghts" in str(e)
    else:
        raise AssertionError("a misspelled config key was silently ignored")
    cfg = RS.load_config(write_cfg("merge", model="qwen3-4b", files={"noise": "en_refine"}))
    assert cfg["files"] == {"noise": "en_refine", "rejection": "en"}
    assert cfg["summarizer"] == "qwen3-4b"
    for p in sorted((HERE / "configs").glob("*.yaml")):          # every shipped config loads
        RS.load_config(p)


# ---------------------------------------------------------------- end to end

def test_end_to_end():
    out = SANDBOX / "e2e"
    cfg = make_cfg("e2e")
    mock = RecordingMock()
    paths = run_with(mock, cfg)
    items = RS.collect_items(cfg)
    n = len(items)
    assert n == 3 * 5 + 3 * 1 + 3 * 3 + 3 * 1  # tune questions x noise rates, per task

    assert [p.name for p in paths] == ["mock_len10_tune.jsonl", "mock_len80_tune.jsonl"]
    assert len(mock.note_calls()) == 2 * 2 * n and len(mock.answer_calls()) == 2 * 2 * n
    fmt = M["notes"].NoteFormat("plain")
    for words, path in zip([10, 80], paths):
        ans = rows(path)
        assert len(ans) == 2 * n
        assert len({(r["task"], r["qid"], r["noise_rate"], r["round"]) for r in ans}) == 2 * n
        assert {r["condition"] for r in ans} == {f"len{words}", f"len{words}-r2"}
        notes = rows(out / "notes" / f"mock_plain-len{words}_{fmt.version}.jsonl")
        assert len(notes) == 2 * n and all(r["note_words"] <= words for r in notes)

    queries = {it["query"] for it in items}
    for m in mock.note_calls():
        assert not any(q in m[-1]["content"] for q in queries)

    # The answering model sees exactly RGB's prompt with the note as the only document.
    by_key = {(it["task"], it["qid"], it["noise_rate"]): it for it in items}
    build = M["contexts"].build_messages
    answer_prompts = {m[-1]["content"] for m in mock.answer_calls()}
    for path in paths:
        for r in rows(path):
            it = by_key[(r["task"], r["qid"], r["noise_rate"])]
            expected = build(it["query"], [r["note"]])
            assert expected[-1]["content"] in answer_prompts and expected[0]["role"] == "system"
            assert r["label"] == M["scoring"].label(r["answer"], it["answer"])["correct"]
    for r in rows(paths[0]):      # 10-word notes: no doc longer than the note reaches the answerer
        p = build(by_key[(r["task"], r["qid"], r["noise_rate"])]["query"], [r["note"]])[-1]["content"]
        assert not any(doc in p for it in items for doc in it["docs"] if len(doc.split()) > 10)

    # Round 2 is written from the round-1 note, not from the documents.
    notes10 = rows(out / "notes" / f"mock_plain-len10_{fmt.version}.jsonl")
    resum = [m[-1]["content"] for m in mock.note_calls() if "\nNote:\n" in m[-1]["content"]]
    assert len(resum) == 2 * n
    for r in notes10:
        if r["round"] == 1:
            assert any(p.endswith(f"Note:\n{r['note']}") for p in resum)

    # Mock sanity: the answer sits ~20 words in, so 10-word notes lose it and 80-word notes keep it.
    acc = {w: [r["label"] for r in rows(p) if r["task"] == "noise" and r["noise_rate"] == 0.0 and r["round"] == 1]
           for w, p in zip([10, 80], paths)}
    assert sum(acc[10]) == 0 and sum(acc[80]) == len(acc[80]) == 3


def test_rerun_crash_resume_and_adding_lengths():
    cfg = make_cfg("resume", lengths=[80], rounds=1)
    run_with(RecordingMock(), cfg)
    path = Path(cfg["out_dir"]) / "mock_len80_tune.jsonl"
    before = rows(path)

    again = RecordingMock()
    run_with(again, cfg)
    assert again.calls == [] and rows(path) == before

    # A crash lost the last 5 answers: only those 5 are redone, no notes.
    path.write_text("\n".join(json.dumps(r) for r in before[:-5]) + "\n")
    redo = RecordingMock()
    run_with(redo, cfg)
    assert len(redo.note_calls()) == 0 and len(redo.answer_calls()) == 5
    assert sorted(map(json.dumps, rows(path))) == sorted(map(json.dumps, before))

    # Turning on round 2 later only adds round 2; adding a length leaves len80 alone.
    more = RecordingMock()
    run_with(more, make_cfg("resume", lengths=[30, 80], rounds=2))
    n = len(before)
    assert len(more.note_calls()) == 2 * n + n and len(more.answer_calls()) == 2 * n + n
    assert rows(path)[:n] == before


def test_killed_mid_write_resumes():
    """A job killed while writing leaves a cut-off last line in the notes and results files."""
    cfg = make_cfg("killed", lengths=[80], rounds=1)
    run_with(RecordingMock(), cfg)
    out = Path(cfg["out_dir"])
    path = out / "mock_len80_tune.jsonl"
    notes_path = next((out / "notes").glob("*.jsonl"))
    good, good_notes = rows(path), rows(notes_path)
    # Drop the last 2 answers and the last note, and leave half a line at the end of each file.
    path.write_text("\n".join(json.dumps(r) for r in good[:-2]) + "\n" + json.dumps(good[-2])[:40])
    notes_path.write_text("\n".join(json.dumps(r) for r in good_notes[:-1]) + "\n" + json.dumps(good_notes[-1])[:25])
    redo = RecordingMock()
    run_with(redo, cfg)
    assert len(redo.note_calls()) == 1 and len(redo.answer_calls()) >= 2
    assert sorted(map(json.dumps, rows(path))) == sorted(map(json.dumps, good))
    assert sorted(map(json.dumps, rows(notes_path))) == sorted(map(json.dumps, good_notes))
    # A complete last row that just lacks its newline is kept, and the next append starts cleanly.
    path.write_text("\n".join(json.dumps(r) for r in good[:-1]) + "\n" + json.dumps(good[-1]))
    run_with(RecordingMock(), cfg)
    assert sorted(map(json.dumps, rows(path))) == sorted(map(json.dumps, good))
    # Damage in the middle of a file stops the run instead of silently dropping data.
    lines = path.read_text().splitlines()
    lines[3] = lines[3][:20]
    path.write_text("\n".join(lines) + "\n")
    try:
        run_with(RecordingMock(), cfg)
    except SystemExit as e:
        assert "damaged" in str(e)
    else:
        raise AssertionError("damage in the middle of a results file was ignored")


def test_original_documents_baseline():
    """Baseline mode: the answerer gets RGB's prompt with the same 5 documents the notes are written from."""
    cfg = make_cfg("original", condition="original")
    mock = RecordingMock()
    paths = run_with(mock, cfg)
    assert [p.name for p in paths] == ["mock_original_tune.jsonl"]
    assert not (Path(cfg["out_dir"]) / "notes").exists(), "baseline must not write notes"
    items = RS.collect_items(cfg)
    assert len(mock.note_calls()) == 0 and len(mock.answer_calls()) == len(items)
    prompts = {m[-1]["content"] for m in mock.answer_calls()}
    build = M["contexts"].build_messages
    by_key = {(it["task"], it["qid"], it["noise_rate"]): it for it in items}
    out = rows(paths[0])
    assert len(out) == len(items)
    for r in out:
        it = by_key[(r["task"], r["qid"], r["noise_rate"])]
        assert build(it["query"], it["docs"])[-1]["content"] in prompts
        assert r["condition"] == "original" and r["docs_hash"] == it["docs_hash"]
        assert r["label"] == M["scoring"].label(r["answer"], it["answer"])["correct"]
    # Same documents as the summary run of the same config, row for row.
    summ = rows(run_with(RecordingMock(), make_cfg("original", lengths=[80], rounds=1))[0])
    assert {(r["task"], r["qid"], r["noise_rate"], r["docs_hash"]) for r in summ} == \
           {(r["task"], r["qid"], r["noise_rate"], r["docs_hash"]) for r in out}
    again = RecordingMock()
    run_with(again, cfg)
    assert again.calls == []
    cfg_path = write_cfg("origcheck", model="mock", condition="original", out_dir=cfg["out_dir"])
    code, text = check_run(cfg_path)
    assert code == 0 and "ALL CHECKS PASSED" in text, text


def test_stale_note_is_never_reused():
    cfg = make_cfg("stale", tasks=["counterfactual"], lengths=[80], rounds=1)
    run_with(RecordingMock(), cfg)
    data_file = SANDBOX / "third_party" / "RGB" / "data" / "en_fact.json"
    original = data_file.read_text()
    try:
        data_file.write_text(original.replace("Nice", "Marseille"))
        try:
            run_with(RecordingMock(), cfg)
        except RuntimeError as e:
            assert "different documents" in str(e)
        else:
            raise AssertionError("a note written from old documents was reused")
    finally:
        data_file.write_text(original)


def test_edited_prompt_is_never_mixed_with_old_results():
    cfg = make_cfg("edited", tasks=["counterfactual"], lengths=[80], rounds=1)
    run_with(RecordingMock(), cfg)
    prompt = SANDBOX / "prompts" / "plain.txt"
    original = prompt.read_text()
    try:
        prompt.write_text(original.replace("Summarize", "Briefly summarize"))
        try:
            run_with(RecordingMock(), cfg)
        except SystemExit as e:
            assert "different version" in str(e)
        else:
            raise AssertionError("results from an edited prompt were appended to the old file")
    finally:
        prompt.write_text(original)


def test_role_d_format_plugs_in():
    (SANDBOX / "prompts" / "hedge.txt").write_text(
        "Write one fact per line as: fact | source: doc N | hedged: yes/no. At most {WORDS} words.\n\n"
        "Documents:\n{NUMBERED_DOCS}")
    try:
        cfg = make_cfg("hedge", note_format="hedge", tasks=["noise"], lengths=[80], rounds=1)
        mock = RecordingMock()
        paths = run_with(mock, cfg)
        assert paths[0].name == "mock_hedge-len80_tune.jsonl"
        assert all(r["condition"] == "hedge-len80" and r["note_format"] == "hedge" for r in rows(paths[0]))
        assert all("Document 1: " in m[-1]["content"] for m in mock.note_calls())
        try:   # no hedge_resummary.txt, so round 2 must refuse rather than guess a prompt
            run_with(RecordingMock(), make_cfg("hedge", note_format="hedge", tasks=["noise"], lengths=[80], rounds=2))
        except SystemExit as e:
            assert "hedge_resummary.txt" in str(e)
        else:
            raise AssertionError("round 2 ran without a re-summarizing prompt")
    finally:
        (SANDBOX / "prompts" / "hedge.txt").unlink()


def test_think_leak_is_stripped():
    cfg = make_cfg("think", tasks=["noise"], lengths=[80], rounds=1)
    run_with(RecordingMock(prefix="<think>\nreasoning...\n</think>\n\n"), cfg)
    for r in rows(Path(cfg["out_dir"]) / "mock_len80_tune.jsonl"):
        assert "<think>" not in r["answer"] and "<think>" not in r["note"] and r["think_stripped"] == 1


def test_check_run_passes_good_and_catches_broken():
    cfg_path = write_cfg("checkme", model="mock", lengths=[80], rounds=2, out_dir=str(SANDBOX / "checkme"))
    cfg = RS.load_config(cfg_path)
    run_with(RecordingMock(), cfg)
    code, out = check_run(cfg_path)
    assert code == 0 and "ALL CHECKS PASSED" in out and "FAIL" not in out.split("Samples")[0], out
    assert "note:" in out and "gold:" in out

    path = Path(cfg["out_dir"]) / "mock_len80_tune.jsonl"
    good = rows(path)
    broken = good[:-3] + [dict(good[0])]                  # 3 missing, 1 duplicate
    broken[1] = dict(broken[1], label=1 - broken[1]["label"], note="something else")
    path.write_text("\n".join(json.dumps(r) for r in broken) + "\n")
    code, out = check_run(cfg_path)
    assert code == 1
    for msg in ["expected answers present", "no duplicate answers", "used its cached note", "labels match"]:
        assert any(line.strip().startswith("FAIL") and msg in line for line in out.splitlines()), (msg, out)


def test_rows_include_exact_documents():
    """Every answer row carries the 5 documents the model read (Role D's request)."""
    for cond in ["summary", "original"]:
        cfg = make_cfg(f"docs_{cond}", condition=cond, lengths=[80], rounds=1)
        path = run_with(RecordingMock(), cfg)[0]
        by_key = {(it["task"], it["qid"], it["noise_rate"]): it for it in RS.collect_items(cfg)}
        for r in rows(path):
            it = by_key[(r["task"], r["qid"], r["noise_rate"])]
            assert r["docs"] == it["docs"] and r["docs_hash"] == it["docs_hash"]


def test_source_hedge_format_runs_as_written():
    """Arvind's prompt file, unchanged: {docs} becomes numbered documents, {max_facts} the line limit."""
    kw = dict(note_format="source_hedge_note_v1", max_facts=6, lengths=[80], rounds=1,
              tasks=["noise", "integration"], noise_rates={"noise": [0.0, 0.4, 0.8]})
    cfg = make_cfg("sourcehedge", **kw)
    mock = RecordingMock()
    path = run_with(mock, cfg)[0]
    items = RS.collect_items(cfg)
    assert len(items) == 3 * 3 + 3 * 3
    assert path.name == "mock_source_hedge_note_v1-f6_tune.jsonl"
    notes = mock.note_calls()
    assert len(notes) == len(items)
    for m in notes:
        text = m[-1]["content"]
        assert "Write at most 6 lines." in text and "Document 1: " in text
        assert "{" not in text.split("Documents:")[0], "a placeholder was left unfilled"
        assert not any(it["query"] in text for it in items)
    out = rows(path)
    assert {r["condition"] for r in out} == {"source_hedge_note_v1-f6"} and len(out) == len(items)
    cfg_path = write_cfg("sourcehedge", model="mock", out_dir=cfg["out_dir"], **kw)
    code, text = check_run(cfg_path)
    assert code == 0 and "6-line limit" in text, text
    for bad, msg in [(dict(kw, max_facts=None), "set max_facts"),
                     (dict(kw, note_format="plain"), "no {max_facts} placeholder")]:
        try:
            run_with(RecordingMock(), make_cfg("sourcehedge_bad", **bad))
        except SystemExit as e:
            assert msg in str(e), str(e)
        else:
            raise AssertionError(f"accepted a bad config: {bad}")


def test_one_note_per_document():
    """Per-document mode: each document gets its own note (budget split evenly), joined in order."""
    cfg = make_cfg("perdoc", note_format="per_doc", lengths=[80], rounds=1)
    mock = RecordingMock()
    path = run_with(mock, cfg)[0]
    assert path.name == "mock_per_doc-len80_tune.jsonl"
    items = RS.collect_items(cfg)
    calls = [m[-1]["content"] for m in mock.note_calls()]
    assert len(calls) == sum(len(it["docs"]) for it in items)
    all_docs = {d for it in items for d in it["docs"]}
    queries = {it["query"] for it in items}
    for text in calls:
        assert sum(d in text for d in all_docs) == 1, "each note prompt must hold exactly one document"
        assert not any(q in text for q in queries)
    for it in items:   # the budget is split by the item's own document count
        w = M["notes"].per_doc_words(80, len(it["docs"]))
        assert any(f"at most {w} words" in t and it["docs"][0] in t for t in calls)
    fmt = M["notes"].NoteFormat("per_doc")
    cache = rows(Path(cfg["out_dir"]) / "notes" / f"mock_per_doc-len80_{fmt.version}.jsonl")
    by_key = {(it["task"], it["qid"], it["noise_rate"]): it for it in items}
    build = M["contexts"].build_messages
    answer_prompts = {m[-1]["content"] for m in mock.answer_calls()}
    for n in cache:
        it = by_key[(n["task"], n["qid"], n["noise_rate"])]
        assert len(n["doc_notes"]) == len(it["docs"])
        assert n["note"] == "\n".join(x for x in n["doc_notes"] if x)
        assert build(it["query"], [n["note"]])[-1]["content"] in answer_prompts
    again = RecordingMock()
    run_with(again, cfg)
    assert again.calls == []
    code, text = check_run(write_cfg("perdoc", model="mock", note_format="per_doc", out_dir=cfg["out_dir"]))
    assert code == 0 and "ALL CHECKS PASSED" in text, text


def test_add_docs_backfills_old_files():
    """Old result files (no documents in rows) get them added, verified against saved fingerprints."""
    out = SANDBOX / "backfill"
    summ = run_with(RecordingMock(), make_cfg("backfill", lengths=[80], rounds=1))[0]
    orig = run_with(RecordingMock(), make_cfg("backfill", condition="original"))[0]
    want = {p: rows(p) for p in (summ, orig)}
    # Make them look like the old files: summary rows had neither field, original rows had the hash.
    summ.write_text("".join(json.dumps({k: v for k, v in r.items() if k not in ("docs", "docs_hash")}) + "\n"
                            for r in want[summ]))
    orig.write_text("".join(json.dumps({k: v for k, v in r.items() if k != "docs"}) + "\n" for r in want[orig]))
    with contextlib.redirect_stdout(io.StringIO()):
        assert M["add_docs"].add_docs(summ, out / "notes") == 0   # all verified via the note cache
        assert M["add_docs"].add_docs(orig, out / "notes") == 0   # all verified via the row's own hash
    for p in (summ, orig):
        assert rows(p) == want[p] or [r["docs"] for r in rows(p)] == [r["docs"] for r in want[p]]
        assert Path(str(p) + ".bak").exists()
    # A wrong fingerprint stops it without touching the file.
    bad = rows(orig)
    bad[0]["docs_hash"] = "000000000000"
    for r in bad:
        r.pop("docs")
    orig.write_text("".join(json.dumps(r) + "\n" for r in bad))
    before = orig.read_text()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            M["add_docs"].add_docs(orig, out / "notes")
    except SystemExit as e:
        assert "don't match" in str(e)
    else:
        raise AssertionError("mismatched documents were written")
    assert orig.read_text() == before


if __name__ == "__main__":
    tests = [(k, v) for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    shutil.rmtree(SANDBOX, ignore_errors=True)
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
