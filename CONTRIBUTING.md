# Contributing

- Run the tests before opening a PR:

  ```
  cd tests
  python -m unittest test_store test_extract test_embed test_migrate test_provider_contract test_no_llm_calls -v
  ```

  The suite is stdlib `unittest` (no pytest needed). It loads the plugin by path; set `HERMES_AGENT_SRC`
  to a `hermes-agent` checkout to test against a specific Hermes version.
- One feature per PR. Keep `tests/test_no_llm_calls.py` green: no model-provider imports, and the only
  HTTP is loopback Ollama in `embed.py`. That test is the contract.
- No new runtime dependencies without a good reason — the plugin is stdlib-only.
- Bump `version` in `plugin.yaml`, add a `CHANGELOG.md` line.
- After editing the plugin files, re-run `hermes plugins validate .` locally.
