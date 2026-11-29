"""Tuned ONNX Runtime session options for the onnx-asr Backend Provider.

Verifies the adapter no longer builds inference sessions at library defaults:
the tuned options object is constructed with the intended values and is handed
to ``onnx_asr.load_model``. Critically, the
intra-op thread count stays at the ``0`` sentinel, because any explicit value
disables ONNX Runtime's per-core affinitisation.

No real model is loaded; an in-memory ``onnx_asr`` module records each load.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import onnxruntime as rt
import pytest

from coro.backends.asr.onnx_session import (
    AFFINITISING_INTRA_OP_THREADS,
    SPIN_BACKOFF_MAX,
    SPIN_DURATION_US,
    build_asr_session_options,
)


# ---------------------------------------------------------------------------
# build_asr_session_options
# ---------------------------------------------------------------------------


def test_intra_op_threads_left_at_affinitising_sentinel():
    """The intra-op thread count stays at 0 so ORT keeps per-core affinity."""
    assert AFFINITISING_INTRA_OP_THREADS == 0
    assert build_asr_session_options().intra_op_num_threads == 0


def test_graph_optimization_and_execution_mode_are_explicit():
    """Full graph optimization and sequential execution are asserted, not assumed."""
    options = build_asr_session_options()
    assert options.graph_optimization_level == rt.GraphOptimizationLevel.ORT_ENABLE_ALL
    assert options.execution_mode == rt.ExecutionMode.ORT_SEQUENTIAL
    assert options.enable_mem_pattern is True


def test_thread_pool_spin_settings_are_applied():
    """The spin-tuning config entries ORT benchmarking recommends are set."""
    options = build_asr_session_options()
    assert options.get_session_config_entry("session.intra_op.spin_duration_us") == SPIN_DURATION_US
    assert options.get_session_config_entry("session.intra_op.spin_backoff_max") == SPIN_BACKOFF_MAX


# ---------------------------------------------------------------------------
# build_onnx_asr_adapter wiring
# ---------------------------------------------------------------------------


class InMemoryOnnxAsr:
    """An ``onnx_asr`` module whose ``load_model`` keeps its keyword arguments."""

    def __init__(self) -> None:
        self.loads: list[dict] = []

    def load_model(self, model: str, **kwargs):
        self.loads.append(kwargs)
        loaded = SimpleNamespace()
        loaded.with_timestamps = lambda: loaded
        return loaded


@pytest.fixture
def fake_onnx_asr(monkeypatch) -> InMemoryOnnxAsr:
    """Install an in-memory ``onnx_asr`` module."""
    module = InMemoryOnnxAsr()
    monkeypatch.setitem(sys.modules, "onnx_asr", module)
    return module


def test_load_model_receives_the_tuned_session_options(fake_onnx_asr):
    """``sess_options`` is supplied instead of being left at library defaults."""
    from coro.backends.asr.onnx_asr import build_onnx_asr_adapter

    build_onnx_asr_adapter("nemo-parakeet-tdt-0.6b-v3", device="cpu")

    (load,) = fake_onnx_asr.loads
    options = load["sess_options"]
    assert isinstance(options, rt.SessionOptions)
    assert options.intra_op_num_threads == AFFINITISING_INTRA_OP_THREADS
    assert options.get_session_config_entry("session.intra_op.spin_duration_us") == SPIN_DURATION_US


def test_builder_wires_the_configured_admission_policy(fake_onnx_asr):
    """Concurrency settings reach the adapter's admission controller."""
    from coro.backends.asr.onnx_asr import build_onnx_asr_adapter

    adapter = build_onnx_asr_adapter(
        "nemo-parakeet-tdt-0.6b-v3", device="cpu", max_concurrency=5, max_queue_depth=9
    )

    assert adapter.admission.max_concurrency == 5
    assert adapter.admission.max_queue_depth == 9
