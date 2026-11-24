"""Assembly contract for backends/routing (M2-T2, zero GPU): validation is
fail-fast at assembly (survives -O), the budget preflight covers aux managed
specs before any launch, and a routing-free config keeps the single-backend
path byte-identical."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from eyas.backends.mock import ScriptedMockBackend  # noqa: F401  (registry side effect)
from eyas.backends.normalize import NormalizingBackend
from eyas.backends.routing import RoutingBackend
from eyas.backends.supervisor import ServeSupervisor
from eyas.core.objective import Objective
from eyas.engine.runtime import (
    _shared_supervisor,
    build_context_from_config,
    resolve_routing,
)
from eyas.registry import register_task
from eyas.tasks.base import Prediction, Sample, Task, Variant


@register_task("toy_routing_assembly")
class ToyRoutingAssembly(Task):
    name = "toy_routing_assembly"
    objectives = (Objective(key="accuracy"),)
    default_prompt = "Classify."

    def load_split(self, split: str) -> Sequence[Sample]:
        return [Sample(id="q1", inputs={"question": "q1"}, references={"label": "cat"})]

    def build_request(self, prompt: str, sample: Sample, variant: Variant) -> Any:
        from eyas.backends.base import ChatRequest, system_message, user_message

        return ChatRequest(
            messages=(system_message(prompt), user_message(sample.inputs["question"]))
        )

    def parse_response(self, response: Any, sample: Sample) -> Prediction:
        return Prediction(value=response.text.strip(), raw=response.text)

    def score(self, prediction: Prediction, sample: Sample) -> dict[str, float]:
        return {"accuracy": 1.0 if prediction.value == sample.references["label"] else 0.0}


def _mock(responses: list[str]) -> dict[str, Any]:
    return {"name": "mock", "params": {"responses": responses, "cycle": True}}


def _managed(path: str, gmu: float) -> dict[str, Any]:
    return {"name": "vllm", "params": {"model_path": path, "gpu_memory_utilization": gmu}}


def _cfg(
    *,
    backend: dict[str, Any] | None = None,
    backends: dict[str, Any] | None = None,
    routing: dict[str, str] | None = None,
) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "run": {"name": "routing_assembly", "seed": 0},
        "task": {"name": "toy_routing_assembly", "params": {"demos": {"n_shots": 0}}},
        "protocol": {"name": "identity"},
        "backend": backend or _mock(["cat"]),
        "eval_model": {"name": "absolute"},
        "budget": {"name": "flat"},
        "strategy": {"name": "raw"},
    }
    if backends is not None:
        cfg["backends"] = backends
    if routing is not None:
        cfg["routing"] = routing
    return cfg


def test_no_routing_config_assembles_single_backend() -> None:
    ctx = build_context_from_config(_cfg())
    assert isinstance(ctx.evaluator.backend, NormalizingBackend)
    assert not isinstance(ctx.evaluator.backend, RoutingBackend)


def test_routing_assembly_shape() -> None:
    cfg = _cfg(backends={"opt": _mock(["a new prompt"])}, routing={"generate": "opt"})
    ctx = build_context_from_config(cfg)
    backend = ctx.evaluator.backend
    assert isinstance(backend, RoutingBackend)
    assert backend.routing == {"generate": "opt"}
    assert set(backend.backends) == {"exec", "opt"}
    assert all(isinstance(b, NormalizingBackend) for b in backend.backends.values())


def test_unknown_tier_key_refused() -> None:
    cfg = _cfg(backends={"opt": _mock(["x"])}, routing={"genrate": "opt"})
    with pytest.raises(ValueError, match="generate"):
        resolve_routing(cfg)


def test_unknown_backend_value_refused() -> None:
    cfg = _cfg(backends={"opt": _mock(["x"])}, routing={"generate": "ghost"})
    with pytest.raises(ValueError, match="ghost"):
        resolve_routing(cfg)


def test_exec_name_reserved() -> None:
    cfg = _cfg(backends={"exec": _mock(["x"])})
    with pytest.raises(ValueError, match="exec"):
        resolve_routing(cfg)


def test_aux_sampling_refused() -> None:
    cfg = _cfg(backends={"opt": {**_mock(["x"]), "sampling": {"thinking": False}}})
    with pytest.raises(ValueError, match="sampling"):
        resolve_routing(cfg)


def test_budget_sum_includes_aux_before_any_launch() -> None:
    cfg = _cfg(backend=_managed("/m/a", 0.5), backends={"opt": _managed("/m/b", 0.46)})
    with pytest.raises(ValueError, match="0.95"):
        build_context_from_config(cfg)


def test_shared_supervisor_preflight_includes_aux(tmp_path: Path) -> None:
    over = _cfg(backend=_managed("/m/a", 0.5), backends={"opt": _managed("/m/b", 0.46)})
    with pytest.raises(ValueError, match="0.95"):
        _shared_supervisor([over], tmp_path)
    ok = _cfg(backend=_managed("/m/a", 0.5), backends={"opt": _managed("/m/b", 0.45)})
    assert isinstance(_shared_supervisor([ok], tmp_path), ServeSupervisor)
