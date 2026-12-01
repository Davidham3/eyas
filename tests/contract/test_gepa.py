"""Contract tests (GEPA): reflection template/parsing fidelity to the reference
engine (arXiv:2507.19457, ICLR 2026, gepa-ai/gepa), Pareto parent selection,
epoch-shuffled minibatches, strict-improvement acceptance, and checkpoint state
round-trip."""

from __future__ import annotations

from eyas.backends.base import ChatRequest, ChatResponse, SamplingConfig, user_text
from eyas.backends.mock import ScriptedMockBackend
from eyas.engine import builtin  # noqa: F401  trigger registration
from eyas.engine.domain import Prompt, SampleOutcome
from eyas.engine.evaluation import AbsoluteEvalModel
from eyas.engine.genio import GEN_MARKER
from eyas.engine.registry import get as registry_get
from eyas.engine.strategies.gepa import (
    DEFAULT_REFLECTION_TEMPLATE,
    GepaConfig,
    GepaState,
    GepaStrategy,
    _parse_proposal,
)
from eyas.engine.strategy import build_run_context
from eyas.tasks.protocol import IdentityProtocol
from tests.contract.helpers import _LABELS, ToyMCQ, _run

EVAL_MODEL = AbsoluteEvalModel(produces=frozenset({"accuracy", "parse_fail"}))


def _gepa_mock(instruction: str) -> ScriptedMockBackend:
    def responder(request: ChatRequest, sampling: SamplingConfig, idx: int) -> ChatResponse:
        sys_msgs = [m for m in request.messages if m.role == "system"]
        sys_text = "".join(p.text for p in sys_msgs[0].content) if sys_msgs else ""
        if GEN_MARKER in sys_text:
            return ChatResponse(text=f"```\n{instruction}\n```")
        label = _LABELS.get(user_text(request), "")
        return ChatResponse(text=label if "step by step" in sys_text.lower() else "wrong")

    return ScriptedMockBackend(responder=responder)


def _ctx(config: GepaConfig, backend, seed: int = 7):
    ctx = build_run_context(
        GepaStrategy,
        config,
        ToyMCQ(),
        IdentityProtocol(),
        backend,
        EVAL_MODEL,
        seed=seed,
    )
    return ctx, GepaStrategy(config, ctx)


def _put(store, prompt_id: str, sid: str, score: float) -> None:
    store.put(
        SampleOutcome(sid, "answer", {"accuracy": score}, correct=score > 0.0),
        prompt_id,
        "train",
    )


# --- end to end -------------------------------------------------------------


def test_gepa_reflective_child_improves_and_wins():
    instruction = "Classify the animal carefully.\nThink step by step."
    backend = _gepa_mock(instruction)
    result = _run(
        GepaStrategy,
        GepaConfig(iterations=1, minibatch_size=2),
        ToyMCQ(),
        EVAL_MODEL,
        ["Classify the animal."],
        backend=backend,
    )
    assert result.best is not None
    assert result.best.prompt_id == Prompt(instruction).id
    assert result.best.scores["accuracy"] == 1.0


def test_gepa_reflection_request_matches_reference_template():
    backend = _gepa_mock("Classify the animal carefully.\nThink step by step.")
    _run(
        GepaStrategy,
        GepaConfig(iterations=1, minibatch_size=2),
        ToyMCQ(),
        EVAL_MODEL,
        ["Classify the animal."],
        backend=backend,
    )
    gen = [text for text, _ in backend.recorded_requests if GEN_MARKER in text]
    assert len(gen) == 1
    request = gen[0]
    assert "<curr_param>" not in request and "<side_info>" not in request
    assert "Classify the animal." in request
    assert request.count("# Example ") == 2
    assert "## Inputs" in request and "## Generated Outputs" in request
    assert "## Feedback" in request
    assert "wrong" in request and "Expected: cat" in request
    assert "Provide the new instructions within ``` blocks." in DEFAULT_REFLECTION_TEMPLATE
    assert "Provide the new instructions within ``` blocks." in request


def test_gepa_empty_reflection_output_keeps_seed():
    def responder(request: ChatRequest, sampling: SamplingConfig, idx: int) -> ChatResponse:
        sys_msgs = [m for m in request.messages if m.role == "system"]
        sys_text = "".join(p.text for p in sys_msgs[0].content) if sys_msgs else ""
        if GEN_MARKER in sys_text:
            return ChatResponse(text="   ")
        return ChatResponse(text="wrong")

    result = _run(
        GepaStrategy,
        GepaConfig(iterations=2, minibatch_size=2),
        ToyMCQ(),
        EVAL_MODEL,
        ["Classify the animal."],
        backend=ScriptedMockBackend(responder=responder),
    )
    assert result.best is not None
    assert result.best.prompt_id == Prompt("Classify the animal.").id


# --- reference parsing ------------------------------------------------------


def test_parse_proposal_takes_outer_fence_and_drops_info_line():
    assert _parse_proposal("```\nDo X.\n```") == "Do X."
    assert _parse_proposal("```markdown\nDo X.\n```") == "Do X."
    assert _parse_proposal('```json extra="a b"\nDo X.\n```') == "Do X."
    assert _parse_proposal("```\nline one\nline two\n```") == "line one\nline two"
    assert _parse_proposal("Do X.") == "Do X."
    assert _parse_proposal("```Do X.```") == "Do X."


def test_parse_proposal_keeps_first_line_when_it_is_prose():
    assert _parse_proposal("```\nClassify carefully.\nBe brief.\n```") == (
        "Classify carefully.\nBe brief."
    )


# --- Pareto selection -------------------------------------------------------


def test_remove_dominated_programs_keeps_a_common_survivor():
    front = {"q1": {"a", "b"}, "q2": {"a", "c"}}
    agg = {"a": 0.5, "b": 0.4, "c": 0.9}
    cleaned = GepaStrategy._remove_dominated(front, agg)
    assert cleaned == {"q1": {"a"}, "q2": {"a"}}


def test_select_parent_picks_the_program_covering_both_fronts():
    ctx, strategy = _ctx(GepaConfig(), _gepa_mock("x"))
    a, b, c = Prompt("a"), Prompt("b"), Prompt("c")
    _put(ctx.evaluator.store, a.id, "q1", 1.0)
    _put(ctx.evaluator.store, a.id, "q2", 0.0)
    _put(ctx.evaluator.store, b.id, "q1", 0.0)
    _put(ctx.evaluator.store, b.id, "q2", 1.0)
    _put(ctx.evaluator.store, c.id, "q1", 1.0)
    _put(ctx.evaluator.store, c.id, "q2", 1.0)
    state = GepaState(pool=[a, b, c])
    for _ in range(5):
        assert strategy._select_parent(state).id == c.id


# --- epoch-shuffled minibatch stream ---------------------------------------


def test_minibatch_stream_is_deterministic_and_padded():
    state_a = GepaState(pool=[Prompt("seed")])
    state_b = GepaState(pool=[Prompt("seed")])
    _, strategy_a = _ctx(GepaConfig(minibatch_size=3), _gepa_mock("x"), seed=11)
    _, strategy_b = _ctx(GepaConfig(minibatch_size=3), _gepa_mock("x"), seed=11)
    first = strategy_a._minibatch_ids(state_a)
    second = strategy_b._minibatch_ids(state_b)
    assert first == second
    assert len(first) == len(set(first)) == 2
    assert set(first) == {"q1", "q2"}
    # the padded stream is consumed in whole chunks; the next chunk starts a
    # fresh epoch rather than reusing the tail
    again = strategy_a._minibatch_ids(state_a)
    assert again == first


# --- strict-improvement acceptance -----------------------------------------


def _settle(acceptance: str) -> GepaState:
    ctx, strategy = _ctx(GepaConfig(acceptance=acceptance), _gepa_mock("x"))
    seed, child = Prompt("Classify the animal."), Prompt("Answer directly.")
    for sid in ("q1", "q2"):
        _put(ctx.evaluator.store, seed.id, sid, 0.0)
        _put(ctx.evaluator.store, child.id, sid, 0.0)
    state = GepaState(
        pool=[seed, child],
        phase="child_eval",
        pending_ids=["q1", "q2"],
        pending_child=child.id,
        parent_scores=[0.0, 0.0],
    )
    strategy._settle_child(state)
    return state


def test_strict_improvement_rejects_a_tie():
    state = _settle("strict_improvement")
    assert [p.id for p in state.pool] == [Prompt("Classify the animal.").id]


def test_improvement_or_equal_accepts_a_tie():
    state = _settle("improvement_or_equal")
    assert [p.id for p in state.pool] == [
        Prompt("Classify the animal.").id,
        Prompt("Answer directly.").id,
    ]


# --- state / registration ---------------------------------------------------


def test_state_round_trip():
    state = GepaState(
        pool=[Prompt("a"), Prompt("b")],
        iteration=3,
        phase="parent_eval",
        pending_ids=["q1"],
        pending_parent="abc",
        parent_scores=[0.5],
        parent_eval_attempts=1,
        shuffled=["q2", "q1"],
        epoch=2,
        cursor=1,
    )
    clone = GepaState.from_json(state.to_json())
    assert [p.id for p in clone.pool] == [p.id for p in state.pool]
    assert clone.iteration == 3
    assert clone.phase == "parent_eval"
    assert clone.pending_ids == ["q1"]
    assert clone.pending_parent == "abc"
    assert clone.pending_child is None
    assert clone.parent_scores == [0.5]
    assert clone.parent_eval_attempts == 1
    assert clone.shuffled == ["q2", "q1"]
    assert clone.epoch == 2 and clone.cursor == 1


def test_gepa_is_registered():
    assert registry_get("strategy", "gepa") is GepaStrategy
    assert any(module.__name__.endswith(".gepa") for module in builtin.STRATEGIES)
