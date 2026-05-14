import sys
import os
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from model_registry import ModelRegistry, MODEL_SIZES_MB

# ANTI-VIBE GATE — ModelRegistry
# 1. INVARIANTS: All three variants pre-loaded at startup (PRD prohibited: blocking gRPC on load).
# 2. CRASH SAFETY: If startup load fails for a variant, None stored — server must
#    check for None before inference rather than silently proceeding.
# 3. CONTENTION: get() is O(1) dict lookup; concurrent reads are safe (dict read is GIL-safe).
# 4. ADVERSARIAL:
#    (a) Unknown variant name -> KeyError (not AttributeError or silent None)
#    (b) Model file missing -> None stored at startup, warning logged
#    (c) get() before load_all() -> KeyError because _sessions is empty
# 5. OBSERVABILITY: model_variant_active metric shows which sessions loaded successfully.


def test_unknown_variant_raises_key_error():
    r = ModelRegistry.__new__(ModelRegistry)
    r._sessions = {"fp32": MagicMock(), "fp16": MagicMock(), "int8": MagicMock()}
    with pytest.raises(KeyError):
        r.get("fp64")


def test_get_returns_correct_session():
    r = ModelRegistry.__new__(ModelRegistry)
    mock_sess = MagicMock()
    r._sessions = {"fp32": mock_sess, "fp16": MagicMock(), "int8": MagicMock()}
    assert r.get("fp32") is mock_sess


def test_model_sizes_correct():
    assert MODEL_SIZES_MB["fp32"] == 268
    assert MODEL_SIZES_MB["fp16"] == 134
    assert MODEL_SIZES_MB["int8"] == 71


def test_all_loaded_variants_excludes_none():
    r = ModelRegistry.__new__(ModelRegistry)
    r._sessions = {"fp32": MagicMock(), "fp16": None, "int8": MagicMock()}
    loaded = r.all_loaded_variants()
    assert "fp32" in loaded
    assert "int8" in loaded
    assert "fp16" not in loaded


def test_load_all_missing_files_sets_none(tmp_path):
    """load_all() on empty directory stores None for each variant."""
    r = ModelRegistry(model_dir=str(tmp_path))
    r.load_all()
    for v in ("fp32", "fp16", "int8"):
        assert r._sessions[v] is None


def test_get_before_load_raises():
    r = ModelRegistry(model_dir="/tmp")
    with pytest.raises(KeyError):
        r.get("fp32")
