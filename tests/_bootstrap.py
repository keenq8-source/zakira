"""Shared test bootstrap: load the plugin package by path (works from any folder name).

CI sets HERMES_AGENT_SRC to a hermes-agent checkout; locally the Hermes install is used.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_TESTS = Path(__file__).resolve().parent
if str(_TESTS) not in sys.path:
    sys.path.insert(0, str(_TESTS))

_src = os.environ.get("HERMES_AGENT_SRC")
if _src:
    sys.path.insert(0, _src)
else:
    sys.path.insert(0, str(Path(os.environ.get("LOCALAPPDATA", "")) / "hermes" / "hermes-agent"))

if "zakira" not in sys.modules:
    spec = importlib.util.spec_from_file_location(
        "zakira", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["zakira"] = mod
    spec.loader.exec_module(mod)
