"""M0.2 acceptance proof (0.2.0 RFC §E.2, zero GPU): role routing is
feasible at the transport chokepoint with ONE identified seam.

Finding this proof pins (the RFC §A.2 correction): the tier name does NOT
reach the backend today. ``ChatRequest`` carries no tier; the tier lives
only inside ``Strategy.generate`` (counted into ``ctx.tier_requests``,
merged into sampling, then discarded). The resume harness's own tier
classifier works by sampling fingerprint (``max_new_tokens == 512``) — a
heuristic, not a contract. Production routing must thread the tier from
``Strategy.generate`` down to the chokepoint; the precedent for the seam
is ``runtime/trace.py``'s ``_trace_labels`` contextvar.

Propositions pinned here:

1. **Without the seam, transport cannot route by tier** — a routing
   backend sees every request (generate-tier included) as untagged.
2. **With the seam, routing + per-role accounting work with zero
   strategy/evaluator change** — the probe's ``generate`` override is the
   exact three lines production needs inside ``Strategy.generate``; a
   tier->backend table below it splits traffic, and the existing
   ``cost_by_tier`` ledger maps 1:1 onto the routing table (per-role
   accounting needs no new counter).
"""

from __future__ import annotations

import contextvars
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

import pytest

from eyas.backends.base import (
    ChatRequest,
    ChatResponse,
    InferenceBackend,
    SamplingConfig,
    system_message,
    user_message,
)
from eyas.backends.mock import ScriptedMockBackend
from eyas.core.objective import Objective
from eyas.engine.capability import ABSOLUTE_EVAL, CapSpec
from eyas.engine.domain import Prompt, PromptListState
from eyas.engine.registry import register_strategy
from eyas.engine.runtime import run_experiment
from eyas.engine.strategy import Decision, EvalView, Strategy
from eyas.logging import _reset
from eyas.registry import register_backend, register_task
from eyas.tasks.base import Prediction, Sample, Task, Variant

#: Test-local stand-in for the production seam: set inside Strategy.generate,
#: read at the transport chokepoint (precedent: trace._trace_labels).
_current_tier: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "eyas_m02_current_tier", default=None
)

#: capture_tag -> the routing backend instance, so tests can assert which
#: inner mock served which requests after run_experiment assembled it.
_CAPTURES: dict[str, _TierRoutingBackend] = {}


@register_backend("_tier_routing_mock")
class _TierRoutingBackend(InferenceBackend):
    """tier -> backend table at the transport layer: untagged traffic (the
    evaluator's deployment-sampling calls) rides exec; tagged traffic rides
    opt. Batch-level routing is exact today: one agenerate call = one call
    path = one tier."""

    name = "_tier_routing_mock"

    def __init__(
        self,
        exec_responses: Sequence[str],
        opt_responses: Sequence[str],
        capture_tag: str,
        cycle: bool = True,
    ) -> None:
        self.exec = ScriptedMockBackend(responses=list(exec_responses), cycle=cycle)
        self.opt = ScriptedMockBackend(responses=list(opt_responses), cycle=cycle)
        _CAPTURES[capture_tag] = self

    async def agenerate(
        self, requests: Sequence[ChatRequest], sampling: SamplingConfig
    ) -> list[ChatResponse]:
        target = self.exec if _current_tier.get() is None else self.opt
        return await target.agenerate(requests, sampling)

    def close(self) -> None:
        self.exec.close()
        self.opt.close()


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
    thread_tier: bool = True


@register_strategy("_routing_probe")
class _RoutingProbe(Strategy):
    """Evaluate seed -> one generate-tier instruction call -> evaluate the
    child -> finish. ``thread_tier`` toggles the seam: True simulates the
    production change (three lines inside Strategy.generate); False is
    today's behavior, where the tier dies before the chokepoint."""

    config_cls: ClassVar[type] = _RoutingProbeConfig
    state_cls: ClassVar[type] = PromptListState
    capabilities: ClassVar[CapSpec] = CapSpec(
        name="_routing_probe", requires_eval=frozenset({ABSOLUTE_EVAL})
    )

    def expected_rounds(self) -> int | None:
        return 2

    def generate(self, requests: Sequence[ChatRequest], tier: str = "generate") -> list[str]:
        if not self.config.thread_tier:
            return super().generate(requests, tier)
        token = _current_tier.set(tier)
        try:
            return super().generate(requests, tier)
        finally:
            _current_tier.reset(token)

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


def _cfg(tag: str, *, thread_tier: bool) -> dict[str, object]:
    return {
        "run": {"name": "routing_proof", "seed": 0},
        "task": {"name": "toy_routing"},
        "protocol": {"name": "identity"},
        "backend": {
            "name": "_tier_routing_mock",
            "params": {
                "exec_responses": ["cat"],
                "opt_responses": ["Classify the animal with care."],
                "capture_tag": tag,
            },
        },
        "eval_model": {"name": "absolute"},
        "budget": {"name": "flat"},
        "strategy": {"name": "_routing_probe", "params": {"thread_tier": thread_tier}},
    }


def test_without_seam_tier_is_invisible_at_transport(tmp_path):
    run_experiment(_cfg("no_seam", thread_tier=False), output_dir=tmp_path / "run")
    backend = _CAPTURES["no_seam"]
    # The generate-tier call happened (the ledger counts it) but arrived
    # untagged: transport cannot distinguish it from eval traffic.
    assert backend.opt.call_count == 0
    assert backend.exec.call_count == 5  # 1 generate + 2 prompts x 2 samples
    payload = json.loads((tmp_path / "run" / "result.json").read_text(encoding="utf-8"))
    assert payload["cost_by_tier"] == {"generate": 1}


def test_tier_routing_splits_traffic_and_ledger(tmp_path):
    run_experiment(_cfg("seam", thread_tier=True), output_dir=tmp_path / "run")
    backend = _CAPTURES["seam"]
    # Exactly the generate-tier request rode opt; every eval request rode exec.
    assert backend.opt.call_count == 1
    assert backend.exec.call_count == 4
    opt_text = backend.opt.recorded_requests[0][0]
    assert "Propose a better instruction." in opt_text
    for text, _parts in backend.exec.recorded_requests:
        assert "Classify the animal" in text
        assert "Propose a better instruction." not in text
    # The existing per-tier ledger maps 1:1 onto the routing table: per-role
    # accounting needs no new counter, only the tier->role resolution.
    payload = json.loads((tmp_path / "run" / "result.json").read_text(encoding="utf-8"))
    assert payload["cost_by_tier"] == {"generate": 1}
    assert payload["cost_by_tier"]["generate"] == backend.opt.call_count
