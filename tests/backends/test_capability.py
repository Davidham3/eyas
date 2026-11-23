"""Assembly-time resource intersection: backends declare ``max_images``
and the strategy's ResourceProfile is checked against that declaration when
the RunContext is built — an over-limit assembly is a startup ValueError, not
a planner rejection paid for request by request after the run starts.

Propositions:
(a) a synthetic strategy consuming 2 images per request + a backend declaring
    max_images=1 -> build_run_context raises at assembly;
(b) max_images=None (unknown / server-side limit) -> the bound is skipped;
(c) an explicit backend_limits argument overrides the backend declaration.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import pytest

import eyas.builtin  # noqa: F401  trigger task/backend registration
import eyas.engine.builtin  # noqa: F401  trigger strategy/eval-model registration
from eyas.backends.base import ChatRequest, ChatResponse, user_message
from eyas.backends.mock import ScriptedMockBackend
from eyas.core.objective import Objective
from eyas.engine.capability import (
    ABSOLUTE_EVAL,
    BackendLimits,
    CapSpec,
    EvalModelCap,
    ResourceProfile,
    TaskCap,
    validate_assembly,
)
from eyas.engine.domain import OptimizerState, Prompt, PromptListState
from eyas.engine.evaluation import AbsoluteEvalModel
from eyas.engine.strategy import Decision, EvalView, Strategy, build_run_context
from eyas.tasks.base import Prediction, Sample, Task, Variant
from eyas.tasks.protocol import IdentityProtocol


class _ToyTask(Task):
    name = "toy_images"
    objectives = (Objective(key="accuracy"),)
    default_prompt = "Classify."

    def load_split(self, split: str) -> Sequence[Sample]:
        return [Sample(id="q1", inputs={"question": "q1"}, references={"label": "cat"})]

    def build_request(self, prompt: str, sample: Sample, variant: Variant) -> ChatRequest:
        return ChatRequest(messages=(user_message(sample.inputs["question"]),))

    def parse_response(self, response: ChatResponse, sample: Sample) -> Prediction:
        return Prediction(value=response.text.strip(), raw=response.text)

    def score(self, prediction: Prediction, sample: Sample) -> dict[str, float]:
        return {"accuracy": 1.0}


@dataclass
class _TwoImageConfig:
    """No parameter fields: the resource profile is fixed at 2 images."""


class _TwoImageStrategy(Strategy):
    """Synthetic fixture: consumes 2 images per request (the ape demo shape)."""

    config_cls: ClassVar[type] = _TwoImageConfig
    state_cls: ClassVar[type] = PromptListState
    capabilities: ClassVar[CapSpec] = CapSpec(
        name="_test_two_image",
        requires_eval=frozenset({ABSOLUTE_EVAL}),
        resource_profile=ResourceProfile(max_images=2),
    )

    def init(self, seeds: Sequence[Prompt]) -> OptimizerState:
        return PromptListState(candidates=list(seeds), round_idx=0)

    def step(self, state: OptimizerState, view: EvalView) -> Decision:
        assert isinstance(state, PromptListState)
        return Decision("finish", best_id=state.candidates[0].id)


class _OneImageBackend(ScriptedMockBackend):
    """Backend declaring a one-image engine limit (the vllm default shape)."""

    max_images = 1


def _assemble(backend: Any, **kw: Any) -> Any:
    return build_run_context(
        _TwoImageStrategy,
        _TwoImageConfig(),
        _ToyTask(),
        IdentityProtocol(),
        backend,
        AbsoluteEvalModel(produces=frozenset({"accuracy", "parse_fail"})),
        **kw,
    )


def test_validate_assembly_reports_image_intersection():
    # The pure rule: an explicit BackendLimits bound produces the violation text.
    violations = validate_assembly(
        _TwoImageStrategy.capabilities,
        TaskCap(name="toy_images", metrics=frozenset({"accuracy"}), optimize_key="accuracy"),
        [
            EvalModelCap(
                name="absolute",
                semantics=frozenset({ABSOLUTE_EVAL}),
                produces=frozenset({"accuracy"}),
            )
        ],
        BackendLimits(max_images=1),
    )
    assert any("2 images per request" in v and "backend limit of 1" in v for v in violations)


def test_over_limit_strategy_rejected_at_assembly():
    # (a) The backend's declaration must reach validate_assembly through
    # build_run_context's fallback (no explicit backend_limits argument).
    with pytest.raises(ValueError, match="exceeding the backend limit of 1"):
        _assemble(_OneImageBackend(responses=["cat"], cycle=True))


def test_unknown_backend_limit_skips_intersection():
    # (b) None = unknown/server-side: the bound is honestly skipped.
    ctx = _assemble(ScriptedMockBackend(responses=["cat"], cycle=True))
    assert ctx.primary_objective.key == "accuracy"


def test_explicit_backend_limits_win_over_declaration():
    # The explicit argument keeps overriding what the backend declares.
    ctx = _assemble(
        _OneImageBackend(responses=["cat"], cycle=True),
        backend_limits=BackendLimits(max_images=2),
    )
    assert ctx.primary_objective.key == "accuracy"
