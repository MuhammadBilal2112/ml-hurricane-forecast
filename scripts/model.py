"""Re-export shim for the model class.

The actual definition lives in scripts/05_model.py per the project's
numbered-script naming convention. Python module names cannot start with a
digit, so this file loads `05_model.py` by absolute path and re-exports
HurricaneMLP. Use this shim for normal imports:

    from scripts.model import HurricaneMLP
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

_SOURCE = Path(__file__).with_name("05_model.py")
_spec = importlib.util.spec_from_file_location("_hurricane_model_05", _SOURCE)
assert _spec is not None and _spec.loader is not None, f"failed to load {_SOURCE}"
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

HurricaneMLP = _mod.HurricaneMLP

__all__ = ["HurricaneMLP"]
