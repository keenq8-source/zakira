# Changelog

## 1.0.0 — 2026-12-23

First public release.

- SQLite fact store at `$HERMES_HOME/zakira/zakira.db`: facts with `kind` (told / inferred / rule), `trust`,
  `valid_from` / `valid_to`, `superseded_by`, `source`; `text_hash` unique so adds are idempotent.
- Recall: FTS5 prefix search + optional local Ollama embeddings (`bge-m3`, cosine) + one entity hop;
  trust filter; char-capped prompt block; greetings recall nothing.
- Lifecycle: `supersede` / `correct` / `retire` keep history instead of overwriting.
- Capture: rule-based preference/decision sentence extraction (no model), plus a mirror of built-in
  memory writes (add → fact, replace → supersede, remove → retire).
- Tool: `zakira_memory` — `search`, `add`, `correct`, `retire`, `probe`, `contradictions`.
- `migrate_mnemosyne.py` (import a Mnemosyne vault, idempotent) and `backfill_embeddings.py` (resumable).
- No LLM calls in the plugin — enforced by `tests/test_no_llm_calls.py`.
