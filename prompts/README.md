# Note prompts

Each note format is a text file here. In a config, `note_format: <name>` uses `<name>.txt` (and `<name>_resummary.txt` for `rounds: 2`).

Placeholders:
- `{WORDS}`: word limit
- `{DOCS}`: the documents
- `{NUMBERED_DOCS}` or `{docs}`: the documents labeled "Document 1:", "Document 2:", ...
- `{DOC}`: one document. The prompt runs once per document and the notes get joined. `{WORDS}` is then the per-document share (80 / 5 = 16).
- `{max_facts}`: line limit (set `max_facts` in the config)
- `{NOTE}`: the previous note (only in `_resummary` prompts)

The question is never given to these prompts.

Formats: `plain` (main one), `source_hedge_note_v1` (Arvind's), `per_doc` (one note per document).

If you edit a prompt, the code treats it as a new version and won't mix it with old results. Freeze the prompts before the final runs.
