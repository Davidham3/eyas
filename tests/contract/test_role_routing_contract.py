"""M2-T3 contract (RFC §A.2, zero GPU): the production seam routes every
tier at the transport chokepoint with zero strategy/evaluator change.

``Strategy.generate`` sets ``current_tier`` around the call (the three-line
seam the M0.2 proof pinned); the assembly-built RoutingBackend reads it one
layer below. These tests drive that exact production path — no probe
override, no test-local router — through ``run_experiment``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

import pytest

from eyas.backends.base import ChatRequest, system_message, user_message
from eyas.backends.mock import ScriptedMockBackend, register_backend
from eyas.core.objective import Objective
from eyas.engine.capability import ABSOLUTE_EVAL, CapSpec
from eyas.engine.domain import Prompt, PromptListState
from eyas.engine.registry import register_strategy
from eyas.engine.runtime import run_experiment
from eyas.engine.strategy import Decision, EvalView, Strategy
from eyas.logging import _reset
from eyas.registry import register_task
from eyas.tasks.base import Prediction, Sample, Task, Variant

#: capture_tag -> the assembled backend instance, so tests can assert which
#: role served which requests after run_experiment built the routing table.
_CAPTURES: dict[str, _CaptureMock] = {}

_TIERS = ("generate", "evolve", "gradient", "synonym", "compare")


@register_backend("_routing_capture")
class _CaptureMock(ScriptedMockBackend):
    name = "_routing_capture"

    def __init__(self, responses: Sequence[str], capture_tag: str) -> None:
        super().__init__(responses=list(responses), cycle=True)
        _CAPTURES[capture_tag] = self


@pytest.fixture(autouse=True)
def _isolated_logging():
    _reset()
    yield
    _reset()


@register_task("toy_routing_contract")
class ToyRoutingContract(Task):
    name = "toy_routing_contract"
    objectives = (Objective(key="accuracy"),)
    default_prompt = "Classify the animal."

    def load_split(self, split: str) -> Sequence[Sample]:
        return [
            Sample(id="q1", inputs={"question": "q1"}, references={"label": "cat"}),
            Sample(id="q2", inputs={"question": "q2"}, references={"label": "cat"}),
        ]

    def build_request(self, prompt: str, sample: Sample, variant: Variant) -> ChatRequest:
        return ChatRequest(
            messages=(system_message(prompt), user_message(sample.inputs["question"]))
        )

    def parse_response(self, response, sample: Sample) -> Prediction:
        return Prediction(value=response.text.strip(), raw=response.text)

    def score(self, prediction: Prediction, sample: Sample) -> dict[str, float]:
        return {"accuracy": 1.0 if prediction.value == sample.references["label"] else 0.0}


@dataclass
class _ProbeConfig:
    pass


@register_strategy("_five_tier_probe")
class _FiveTierProbe(Strategy):
    """Evaluate seed -> one generate call per tier -> finish. Uses the
    production ``Strategy.generate`` verbatim: the seam under test is the
    real one, not a probe override."""

    config_cls: ClassVar[type] = _ProbeConfig
    state_cls: ClassVar[type] = PromptListState
    capabilities: ClassVar[CapSpec] = CapSpec(
        name="_five_tier_probe", requires_eval=frozenset({ABSOLUTE_EVAL})
    )

    def expected_rounds(self) -> int | None:
        return 2

    def init(self, seeds: Sequence[Prompt]) -> PromptListState:
        return PromptListState(candidates=[seeds[0]])

    def step(self, state: PromptListState, view: EvalView) -> Decision:
        seed = state.candidates[0]
        if not view.evaluated(seed):
            return Decision("evaluate", prompts=(seed,))
        if len(state.candidates) == 1:
            for tier in _TIERS:
                replies = self.generate(
                    [
                        ChatRequest(
                            messages=(
                                system_message("optimizer"),
                                user_message(f"tier:{tier}"),
                            )
                        )
                    ],
                    tier=tier,
                )
                state.candidates.append(Prompt(replies[0]))
        return Decision("finish", best_id=seed.id)


def _cfg(tag: str, routing: dict[str, str]) -> dict[str, object]:
    return {
        "run": {"name": "routing_contract", "seed": 0},
        "task": {"name": "toy_routing_contract", "params": {"demos": {"n_shots": 0}}},
        "protocol": {"name": "identity"},
        "backend": {
            "name": "_routing_capture",
            "params": {"responses": ["cat"], "capture_tag": f"{tag}:exec"},
        },
        "backends": {
            "opt": {
                "name": "_routing_capture",
                "params": {"responses": ["ok"], "capture_tag": f"{tag}:opt"},
            },
            "judge": {
                "name": "_routing_capture",
                "params": {"responses": ["ok"], "capture_tag": f"{tag}:judge"},
            },
        },
        "routing": routing,
        "eval_model": {"name": "absolute"},
        "budget": {"name": "flat"},
        "strategy": {"name": "_five_tier_probe"},
    }


def test_five_tiers_route_to_named_backends(tmp_path):
    routing = {
        "generate": "opt",
        "evolve": "opt",
        "gradient": "opt",
        "synonym": "opt",
        "compare": "judge",
    }
    run_experiment(_cfg("five", routing), output_dir=tmp_path / "run")
    exec_mock = _CAPTURES["five:exec"]
    opt_mock = _CAPTURES["five:opt"]
    judge_mock = _CAPTURES["five:judge"]
    assert opt_mock.call_count == 4
    assert judge_mock.call_count == 1
    assert exec_mock.call_count == 2  # seed eval: 2 samples, never the optimizer
    for tier in ("generate", "evolve", "gradient", "synonym"):
        assert any(f"tier:{tier}" in text for text, _ in opt_mock.recorded_requests)
    assert "tier:compare" in judge_mock.recorded_requests[0][0]


def test_eval_traffic_never_rides_opt(tmp_path):
    routing = {tier: "opt" for tier in _TIERS}
    run_experiment(_cfg("all_opt", routing), output_dir=tmp_path / "run")
    exec_mock = _CAPTURES["all_opt:exec"]
    opt_mock = _CAPTURES["all_opt:opt"]
    assert opt_mock.call_count == 5
    assert exec_mock.call_count == 2
    for text, _parts in exec_mock.recorded_requests:
        assert "Classify the animal." in text
        assert "optimizer" not in text
    for text, _parts in opt_mock.recorded_requests:
        assert "optimizer" in text


def test_ledger_keys_carry_role(tmp_path):
    routing = {
        "generate": "opt",
        "evolve": "opt",
        "gradient": "opt",
        "synonym": "opt",
        "compare": "judge",
    }
    run_experiment(_cfg("ledger", routing), output_dir=tmp_path / "run")
    payload = json.loads((tmp_path / "run" / "result.json").read_text(encoding="utf-8"))
    # role resolves from the same table transport routes by; eval traffic is
    # untagged and never enters the tier ledger.
    assert payload["cost_by_tier"] == {
        "opt:generate": 1,
        "opt:evolve": 1,
        "opt:gradient": 1,
        "opt:synonym": 1,
        "judge:compare": 1,
    }
