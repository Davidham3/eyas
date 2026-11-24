"""M0.2 acceptance proof (0.2.0 RFC §E.2, zero GPU), upgraded at M2-T3 to
the production seam: role routing works end-to-end through the real
``Strategy.generate`` + assembly-built RoutingBackend.

The original M0.2 finding (eyas cb279a5): the tier name did NOT reach the
backend — ``ChatRequest`` carries no tier; it died inside
``Strategy.generate``. The fix is the single seam the proof simulated:
``Strategy.generate`` now sets ``current_tier`` around the call (precedent:
``runtime/trace.py``'s ``_trace_labels``), and routing reads it at the
transport chokepoint. No probe override remains — the strategy below calls
plain ``self.generate``.

Propositions pinned here:

1. **Without a routing entry, a tagged tier cannot change role** — the
   generate-tier call is counted in the ledger but rides exec like all
   eval traffic (the tier->role table is the only role switch).
2. **With routing, traffic splits and the ledger agrees** — ``cost_by_tier``
   keys are ``role:tier``, resolved from the same table transport routes by
   (per-role accounting needs no new counter).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

import pytest

from eyas.backends.base import ChatRequest, ChatResponse, system_message, user_message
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

#: capture_tag -> the assembled backend instance (same observation trick as
#: the M2-T3 contract file, kept local so the proof stands alone).
_CAPTURES: dict[str, _ProofCapture] = {}


@register_backend("_proof_capture")
class _ProofCapture(ScriptedMockBackend):
    name = "_proof_capture"

    def __init__(self, responses: Sequence[str], capture_tag: str) -> None:
        super().__init__(responses=list(responses), cycle=True)
        _CAPTURES[capture_tag] = self


@pytest.fixture(autouse=True)
def _isolated_logging():
    _reset()
    yield
    _reset()


@register_task("toy_routing")
class ToyRouting(Task):
    name = "toy_routing"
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

    def parse_response(self, response: ChatResponse, sample: Sample) -> Prediction:
        return Prediction(value=response.text.strip(), raw=response.text)

    def score(self, prediction: Prediction, sample: Sample) -> dict[str, float]:
        return {"accuracy": 1.0 if prediction.value == sample.references["label"] else 0.0}


@dataclass
class _RoutingProbeConfig:
    pass


@register_strategy("_routing_probe")
class _RoutingProbe(Strategy):
    """Evaluate seed -> one generate-tier instruction call -> evaluate the
    child -> finish. Plain production ``self.generate``: the seam under test
    lives in Strategy.generate itself."""

    config_cls: ClassVar[type] = _RoutingProbeConfig
    state_cls: ClassVar[type] = PromptListState
    capabilities: ClassVar[CapSpec] = CapSpec(
        name="_routing_probe", requires_eval=frozenset({ABSOLUTE_EVAL})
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
            replies = self.generate(
                [
                    ChatRequest(
                        messages=(
                            system_message("Propose a better instruction."),
                            user_message("current: " + seed.text),
                        )
                    )
                ],
                tier="generate",
            )
            state.candidates.append(Prompt(replies[0]))
        child = state.candidates[1]
        if not view.evaluated(child):
            return Decision("evaluate", prompts=(child,))
        return Decision("finish", best_id=child.id)


def _cfg(tag: str, routing: dict[str, str]) -> dict[str, object]:
    return {
        "run": {"name": "routing_proof", "seed": 0},
        "task": {"name": "toy_routing", "params": {"demos": {"n_shots": 0}}},
        "protocol": {"name": "identity"},
        "backend": {
            "name": "_proof_capture",
            "params": {"responses": ["cat"], "capture_tag": f"{tag}:exec"},
        },
        "backends": {
            "opt": {
                "name": "_proof_capture",
                "params": {
                    "responses": ["Classify the animal with care."],
                    "capture_tag": f"{tag}:opt",
                },
            }
        },
        "routing": routing,
        "eval_model": {"name": "absolute"},
        "budget": {"name": "flat"},
        "strategy": {"name": "_routing_probe"},
    }


def test_unmapped_tier_stays_on_exec(tmp_path):
    run_experiment(_cfg("no_route", {}), output_dir=tmp_path / "run")
    exec_mock = _CAPTURES["no_route:exec"]
    opt_mock = _CAPTURES["no_route:opt"]
    # The generate-tier call happened (the ledger counts it) but no routing
    # entry maps it: transport keeps it on exec with the eval traffic.
    assert opt_mock.call_count == 0
    assert exec_mock.call_count == 5  # 1 generate + 2 prompts x 2 samples
    payload = json.loads((tmp_path / "run" / "result.json").read_text(encoding="utf-8"))
    assert payload["cost_by_tier"] == {"exec:generate": 1}


def test_tier_routing_splits_traffic_and_ledger(tmp_path):
    run_experiment(_cfg("seam", {"generate": "opt"}), output_dir=tmp_path / "run")
    exec_mock = _CAPTURES["seam:exec"]
    opt_mock = _CAPTURES["seam:opt"]
    # Exactly the generate-tier request rode opt; every eval request rode exec.
    assert opt_mock.call_count == 1
    assert exec_mock.call_count == 4
    opt_text = opt_mock.recorded_requests[0][0]
    assert "Propose a better instruction." in opt_text
    for text, _parts in exec_mock.recorded_requests:
        assert "Classify the animal" in text
        assert "Propose a better instruction." not in text
    # The ledger resolves role from the same table transport routes by:
    # accounting and routing share one source (role:tier keys, RFC §A.4).
    payload = json.loads((tmp_path / "run" / "result.json").read_text(encoding="utf-8"))
    assert payload["cost_by_tier"] == {"opt:generate": 1}
    assert payload["cost_by_tier"]["opt:generate"] == opt_mock.call_count
