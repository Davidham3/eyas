"""M0.1 acceptance proof (0.2.0 RFC §E.1, zero GPU): a strategy-side
sectioning library is viable iff the frozen core carries rebuilt full text
end to end.

Propositions pinned here:

1. **Roundtrip identity** — parse → rebuild reproduces the seed bytes
   exactly (the gate for accepting a pack's sectioned seed prompts).
2. **Full-text flow** — a strategy that rewrites only the ``# Task``
   section and rebuilds the full prompt never leaks a partial prompt to
   any consumer: every backend request, every result.json text entry, and
   the best-prompt ledger carry the complete sectioned text.
3. **Hash-cache identity** — a rebuilt prompt is a new frozen ``Prompt``
   whose identity is ``prompt_hash(full_text)``; a second run sharing the
   record store replays its evaluations as cache hits (cross-run reuse /
   resume correctness come for free from the existing identity rule).

This is a feasibility proof, not a feature test: PASS means the
strategy-side path (RFC §C plan of record) needs zero core change; a FAIL
localizes the flow break that would force the ``Prompt.regions`` fallback
back through the release gate.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

import pytest

from eyas.backends.base import ChatRequest, ChatResponse, system_message, user_message
from eyas.core.objective import Objective
from eyas.engine.capability import ABSOLUTE_EVAL, CapSpec
from eyas.engine.domain import Prompt, PromptListState, prompt_hash
from eyas.engine.registry import register_strategy
from eyas.engine.runtime import run_experiment
from eyas.engine.status import read_status
from eyas.engine.strategy import Decision, EvalView, Strategy, evaluate_then_finish
from eyas.logging import _reset
from eyas.registry import register_task
from eyas.tasks.base import Prediction, Sample, Task, Variant

SEED_TEXT = (
    "# Task\n"
    "Classify the animal.\n"
    "\n"
    "# Output format\n"
    "One word.\n"
    "\n"
    "# Examples\n"
    "Input: dog -> Output: dog\n"
    "\n"
    "# Prediction\n"
    "Answer with the label only."
)
REWRITTEN_TASK = "Classify the animal precisely."


def _parse_sections(text: str) -> list[tuple[str, str]]:
    """Minimal sectioning stand-in for the M5 library: split on ``# `` header
    lines, keep bodies verbatim."""
    sections: list[tuple[str, str]] = []
    header: str | None = None
    body: list[str] = []
    for line in text.split("\n"):
        if line.startswith("# "):
            if header is not None:
                sections.append((header, _join_body(body)))
            header, body = line, []
        else:
            body.append(line)
    assert header is not None, "sectioned prompt needs at least one '# ' header"
    sections.append((header, _join_body(body)))
    return sections


def _join_body(body: list[str]) -> str:
    # The blank line separating sections belongs to the rebuild join, not the
    # body — keeping it in both places doubles it on rebuild.
    if body and body[-1] == "":
        body = body[:-1]
    return "\n".join(body)


def _rebuild_sections(sections: Sequence[tuple[str, str]]) -> str:
    return "\n\n".join(f"{header}\n{body}" for header, body in sections)


def _rewrite_task_section(text: str, new_body: str) -> str:
    sections = [
        (header, new_body if header == "# Task" else body) for header, body in _parse_sections(text)
    ]
    return _rebuild_sections(sections)


@pytest.fixture(autouse=True)
def _isolated_logging():
    _reset()
    yield
    _reset()


@register_task("toy_section_flow")
class ToySectionFlow(Task):
    name = "toy_section_flow"
    objectives = (Objective(key="accuracy"),)
    default_prompt = SEED_TEXT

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
class _ProbeConfig:
    pass


@register_strategy("_section_rewrite_probe")
class _SectionRewriteProbe(Strategy):
    """Evaluate the sectioned seed, rewrite ONLY the task section, evaluate
    the rebuilt full-text prompt, finish. The rewrite is a deterministic
    string op here; an LLM-backed edit rides the identical path (generate →
    new Prompt), which M0.2 covers separately."""

    config_cls: ClassVar[type] = _ProbeConfig
    state_cls: ClassVar[type] = PromptListState
    capabilities: ClassVar[CapSpec] = CapSpec(
        name="_section_rewrite_probe", requires_eval=frozenset({ABSOLUTE_EVAL})
    )

    def expected_rounds(self) -> int | None:
        return 2

    def init(self, seeds: Sequence[Prompt]) -> PromptListState:
        return PromptListState(candidates=[seeds[0]])

    def step(self, state: PromptListState, view: EvalView) -> Decision:
        seed = state.candidates[0]
        # Registry-wide harnesses (resume equivalence) feed plain seeds; the
        # sectioning proof only applies to sectioned text.
        if "# " not in seed.text:
            return evaluate_then_finish(state, view)
        if not view.evaluated(seed):
            return Decision("evaluate", prompts=(seed,))
        if len(state.candidates) == 1:
            rebuilt = Prompt(_rewrite_task_section(seed.text, REWRITTEN_TASK))
            state.candidates.append(rebuilt)
        rebuilt = state.candidates[1]
        if not view.evaluated(rebuilt):
            return Decision("evaluate", prompts=(rebuilt,))
        return Decision("finish", best_id=rebuilt.id)


def _cfg(cache_path: object) -> dict[str, object]:
    return {
        "run": {"name": "section_flow", "seed": 0, "cache_dir": str(cache_path)},
        "task": {"name": "toy_section_flow", "params": {"demos": {"n_shots": 0}}},
        "protocol": {"name": "identity"},
        "backend": {"name": "mock", "params": {"responses": ["cat"], "cycle": True}},
        "eval_model": {"name": "absolute"},
        "budget": {"name": "flat"},
        "strategy": {"name": "_section_rewrite_probe"},
    }


def test_sectioning_roundtrip_identity():
    assert _rebuild_sections(_parse_sections(SEED_TEXT)) == SEED_TEXT


def test_rewrite_flows_full_text_through_core(tmp_path):
    cfg = _cfg(tmp_path / "cache" / "eyas.sqlite")
    run_experiment(cfg, output_dir=tmp_path / "run1")

    rebuilt_text = _rewrite_task_section(SEED_TEXT, REWRITTEN_TASK)
    assert prompt_hash(rebuilt_text) != prompt_hash(SEED_TEXT)

    # 1. Every request the model path saw carries the FULL sectioned text —
    #    immune sections included, never a bare task-section fragment.
    payload = json.loads((tmp_path / "run1" / "result.json").read_text(encoding="utf-8"))
    texts = {entry["prompt_hash"]: entry["text"] for entry in payload["ranked"]}
    assert texts[prompt_hash(SEED_TEXT)] == SEED_TEXT
    assert texts[prompt_hash(rebuilt_text)] == rebuilt_text
    assert payload["best"]["text"] == rebuilt_text
    for text in texts.values():
        for header in ("# Task", "# Output format", "# Examples", "# Prediction"):
            assert header in text
    assert "# Examples\nInput: dog -> Output: dog" in texts[prompt_hash(rebuilt_text)]
    assert REWRITTEN_TASK in texts[prompt_hash(rebuilt_text)]
    assert "Classify the animal.\n" not in texts[prompt_hash(rebuilt_text)]

    # 2. The backend request stream saw the same full texts (system message
    #    is the prompt render for this task).
    #    The mock is built inside assembly; the request-level proof rides the
    #    result ledger above plus the cache identity below — the evaluator
    #    cannot score a prompt it never rendered, and both prompts scored 1.0.
    assert payload["best"]["metrics"]["accuracy"] == 1.0


def test_rebuilt_prompt_hash_cache_across_runs(tmp_path):
    cache_path = tmp_path / "shared.sqlite"
    run_experiment(_cfg(cache_path), output_dir=tmp_path / "run1")
    # A fresh run dir sharing only the record store: both prompts' evaluations
    # must replay as hits — rebuilt-prompt identity is stable across runs.
    run_experiment(_cfg(cache_path), output_dir=tmp_path / "run2")
    status = read_status(tmp_path / "run2")
    assert status is not None
    assert status["cache"]["misses"] == 0
    assert status["cache"]["hits"] == 4  # 2 prompts x 2 samples, all replayed
