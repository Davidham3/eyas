"""gepa: reflective prompt evolution with Pareto candidate selection
(GEPA, arXiv:2507.19457, ICLR 2026; reference engine gepa-ai/gepa).

The paper's loop, phase by phase:

- **baseline** — the seed prompt runs the full split once (the board's shared
  anchor; every method's seed pass);
- **next** — a parent is drawn from the current Pareto front: for each sample id
  the best-scoring pool candidates form that id's front; dominated programs are
  removed (``remove_dominated_programs``), and a parent is sampled with
  probability proportional to how many instance fronts it covers — the
  reference ``ParetoCandidateSelector``. A reflection minibatch of
  ``minibatch_size`` ids is drawn from an epoch-shuffled stream with
  least-frequent padding (``EpochShuffledBatchSampler``);
- **parent_eval** — when the chosen parent lacks recorded outcomes on the
  sampled ids, only those missing pairs are evaluated (a strategy-owned subset
  round through ``Decision(items=...)``), mirroring the reference engine's
  "evaluate the parent on the minibatch before reflecting";
- **reflect** — one reflection call renders the minibatch as side info
  (inputs / generated output / feedback) under the reference instruction
  proposal template, and the fenced reply becomes the child candidate;
- **child_eval** — the child runs the same minibatch; acceptance is the
  reference default ``strict_improvement`` (new subsample score sum strictly
  greater than the parent's), otherwise the child leaves the pool;
- **final** — every accepted pool candidate that still lacks full-split coverage
  gets a closing full-split round, so the board entry compares candidates on
  the same evidence set.

Engineering deviations (documented):

- the per-sample score and feedback are read from the durable record store
  (rule accuracy + gold reference) rather than an adapter-supplied feedback
  function, so no judge side channel is introduced;
- reflection sees the textual form of the inputs; image/video fields render as
  their path strings (GEPA's reference renderer embeds ``Image`` objects);
- the loop's budget is the plan's rounds/requests (seed pass, one minibatch
  round per iteration, closing full-split pass), not ``max_metric_calls``;
- proposals are single-call and unbatched (the reference engine's
  ``SingleMutationSampling`` default, one reflection per iteration).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal

from eyas.backends.base import ChatRequest, system_message, user_message
from eyas.engine.capability import ABSOLUTE_EVAL, CapSpec
from eyas.engine.domain import OptimizerState, Prompt, SampleOutcome
from eyas.engine.genio import GEN_MARKER, OUT_END, OUT_START, render_sample_reference
from eyas.engine.registry import register_strategy
from eyas.engine.strategy import Decision, EvalView, Strategy, WorkItem
from eyas.logging import get_logger

Phase = Literal["baseline", "next", "parent_eval", "reflect", "child_eval", "final", "done"]

#: The reference engine's ``InstructionProposalSignature.default_prompt_template``
#: (gepa/strategies/instruction_proposal.py), verbatim.
DEFAULT_REFLECTION_TEMPLATE = """I provided an assistant with the following instructions to perform a task for me:
```
<curr_param>
```

The following are examples of different task inputs provided to the assistant along with the assistant's response for each of them, and some feedback on how the assistant's response could be better:
```
<side_info>
```

Your task is to write a new instruction for the assistant.

Read the inputs carefully and identify the input format and infer detailed task description about the task I wish to solve with the assistant.

Read all the assistant responses and the corresponding feedback. Identify all niche and domain specific factual information about the task and include it in the instruction, as a lot of it may not be available to the assistant in the future. The assistant may have utilized a generalizable strategy to solve the task, if so, include that in the instruction as well.

Provide the new instructions within ``` blocks."""

_MAX_VALUE_CHARS = 2000
_FENCE_INFO_LINE = re.compile(r"[^\s]+(?:[ \t]+[\w-]+=(?:\"[^\"\n]*\"|'[^'\n]*'))*[ \t]*$")

_log = get_logger(__name__)


@dataclass
class GepaConfig:
    #: reflective-mutation iterations (one proposal evaluation each)
    iterations: int = 8
    #: examples shown to the reflection call per iteration (reference default 3)
    minibatch_size: int = 3
    #: reference engine default acceptance criterion
    acceptance: Literal["strict_improvement", "improvement_or_equal"] = "strict_improvement"
    #: override for the reference instruction proposal template
    reflection_template: str | None = None


@dataclass
class GepaState(OptimizerState):
    pool: list[Prompt] = field(default_factory=list)
    iteration: int = 0
    phase: Phase = "baseline"
    #: the minibatch ids drawn for the in-flight iteration (unique, ordered)
    pending_ids: list[str] = field(default_factory=list)
    pending_parent: str | None = None
    pending_child: str | None = None
    #: the parent's minibatch scores (acceptance baseline for the child)
    parent_scores: list[float] = field(default_factory=list)
    parent_eval_attempts: int = 0
    #: epoch-shuffled batch stream (reference EpochShuffledBatchSampler state)
    shuffled: list[str] = field(default_factory=list)
    epoch: int = 0
    cursor: int = 0

    def to_json(self) -> dict[str, Any]:
        return {
            "pool": [p.text for p in self.pool],
            "iteration": self.iteration,
            "phase": self.phase,
            "pending_ids": list(self.pending_ids),
            "pending_parent": self.pending_parent,
            "pending_child": self.pending_child,
            "parent_scores": list(self.parent_scores),
            "parent_eval_attempts": self.parent_eval_attempts,
            "shuffled": list(self.shuffled),
            "epoch": self.epoch,
            "cursor": self.cursor,
        }

    @classmethod
    def from_json(cls, data: Any) -> GepaState:
        return cls(
            pool=[Prompt(t) for t in data.get("pool", [])],
            iteration=int(data.get("iteration", 0)),
            phase=str(data.get("phase", "baseline")),  # type: ignore[arg-type]
            pending_ids=list(data.get("pending_ids", [])),
            pending_parent=data.get("pending_parent"),
            pending_child=data.get("pending_child"),
            parent_scores=[float(s) for s in data.get("parent_scores", [])],
            parent_eval_attempts=int(data.get("parent_eval_attempts", 0)),
            shuffled=list(data.get("shuffled", [])),
            epoch=int(data.get("epoch", 0)),
            cursor=int(data.get("cursor", 0)),
        )


@register_strategy("gepa")
class GepaStrategy(Strategy):
    config_cls: ClassVar[type] = GepaConfig
    state_cls: ClassVar[type] = GepaState
    capabilities: ClassVar[CapSpec] = CapSpec(name="gepa", requires_eval=frozenset({ABSOLUTE_EVAL}))

    # -- durable record reads -------------------------------------------------

    def _outcome(self, prompt: Prompt, sample_id: str) -> SampleOutcome | None:
        return self.ctx.evaluator.store.get(prompt.id, sample_id, self.ctx.eval_split)

    def _score(self, prompt: Prompt, sample_id: str) -> float | None:
        outcome = self._outcome(prompt, sample_id)
        if outcome is None:
            return None
        if outcome.error is not None:
            return 0.0
        value = outcome.scores.get(self.ctx.primary_objective.key)
        if value is not None:
            return float(value)
        return 1.0 if outcome.correct else 0.0

    def _missing_ids(self, prompt: Prompt, ids: Sequence[str]) -> list[str]:
        return [sid for sid in ids if self._outcome(prompt, sid) is None]

    def _full_coverage(self, prompt: Prompt) -> bool:
        return not self._missing_ids(prompt, self.ctx.sample_ids)

    # -- Pareto selection (reference ParetoCandidateSelector) -----------------

    def _pareto_front(self, state: GepaState) -> tuple[dict[str, set[str]], dict[str, float]]:
        front: dict[str, set[str]] = {}
        agg: dict[str, float] = {}
        for prompt in state.pool:
            scores = [
                s for sid in self.ctx.sample_ids if (s := self._score(prompt, sid)) is not None
            ]
            if scores:
                agg[prompt.id] = sum(scores) / len(scores)
        for sid in self.ctx.sample_ids:
            best: float | None = None
            winners: set[str] = set()
            for prompt in state.pool:
                s = self._score(prompt, sid)
                if s is None:
                    continue
                if best is None or s > best:
                    best, winners = s, {prompt.id}
                elif s == best:
                    winners.add(prompt.id)
            if winners:
                front[sid] = winners
        return front, agg

    @staticmethod
    def _remove_dominated(
        front: Mapping[str, set[str]], agg: Mapping[str, float]
    ) -> dict[str, set[str]]:
        """Reference ``remove_dominated_programs``: a program is removable while
        every instance front it covers keeps another survivor; programs are
        visited from the lowest aggregate score upward."""
        remaining = {key: len(programs) for key, programs in front.items()}
        covered: dict[str, list[str]] = {}
        for key, programs in front.items():
            for pid in programs:
                covered.setdefault(pid, []).append(key)
        dominated: set[str] = set()
        for pid in sorted(covered, key=lambda p: agg.get(p, 0.0)):
            keys = covered[pid]
            if all(remaining[key] > 1 for key in keys):
                dominated.add(pid)
                for key in keys:
                    remaining[key] -= 1
        survivors = set(covered) - dominated
        return {
            key: {pid for pid in programs if pid in survivors}
            for key, programs in front.items()
            if any(pid in survivors for pid in programs)
        }

    def _select_parent(self, state: GepaState) -> Prompt:
        front, agg = self._pareto_front(state)
        if not front:
            return state.pool[0]
        front = self._remove_dominated(front, agg)
        by_id = {p.id: p for p in state.pool}
        frequency: Counter[str] = Counter()
        for programs in front.values():
            for pid in programs:
                frequency[pid] += 1
        sampling = [pid for pid, n in frequency.items() for _ in range(n)]
        if not sampling:
            return state.pool[0]
        return by_id[self.derived_rng().choice(sampling)]

    # -- epoch-shuffled minibatch stream (reference EpochShuffledBatchSampler) -

    def _minibatch_ids(self, state: GepaState) -> list[str]:
        ids = list(self.ctx.sample_ids)
        size = max(1, int(self.config.minibatch_size))
        if not ids:
            return []
        if not state.shuffled or state.cursor >= len(state.shuffled):
            rng = self.derived_rng()
            state.shuffled = list(ids)
            rng.shuffle(state.shuffled)
            # pad to a whole number of minibatches with the least frequent id,
            # ties resolved against the last-inserted id (reference Counter rule)
            freqs = Counter(state.shuffled)
            while len(state.shuffled) % size:
                least = min(freqs.values())
                pick = next(sid for sid in reversed(list(freqs)) if freqs[sid] == least)
                state.shuffled.append(pick)
                freqs[pick] += 1
            state.epoch += 1
            state.cursor = 0
        chunk = state.shuffled[state.cursor : state.cursor + size]
        state.cursor += size
        return _unique(chunk)

    # -- reflection -----------------------------------------------------------

    def _side_info(self, state: GepaState) -> list[dict[str, Any]]:
        samples = {s.id: s for s in self.ctx.task.load_split(self.ctx.eval_split)}
        records: list[dict[str, Any]] = []
        for sid in state.pending_ids:
            sample = samples.get(sid)
            if sample is None:
                continue
            outcome = self._outcome_by_id(state.pending_parent, sid)
            records.append(
                {
                    "Inputs": {key: _short_value(value) for key, value in sample.inputs.items()},
                    "Generated Outputs": None if outcome is None else outcome.prediction,
                    "Feedback": self._feedback(sample.references, outcome),
                }
            )
        return records

    def _outcome_by_id(self, prompt_id: str | None, sample_id: str) -> SampleOutcome | None:
        if prompt_id is None:
            return None
        return self.ctx.evaluator.store.get(prompt_id, sample_id, self.ctx.eval_split)

    @staticmethod
    def _feedback(references: Mapping[str, object], outcome: SampleOutcome | None) -> str:
        if outcome is None:
            return "No answer was recorded for this input."
        if outcome.error is not None:
            return f"The answer failed to run: {outcome.error}"
        if outcome.correct:
            return "The answer is correct."
        gold = render_sample_reference(references)
        return f"The answer is incorrect. Expected: {gold}. Got: {outcome.prediction}."

    def _reflection_request(self, state: GepaState, parent: Prompt) -> ChatRequest:
        template = self.config.reflection_template or DEFAULT_REFLECTION_TEMPLATE
        if "<curr_param>" not in template or "<side_info>" not in template:
            raise ValueError("reflection_template must contain <curr_param> and <side_info>")
        prompt = template.replace("<curr_param>", parent.text).replace(
            "<side_info>", _render_side_info(self._side_info(state))
        )
        return ChatRequest(messages=(system_message(GEN_MARKER), user_message(prompt)))

    # -- step machine ---------------------------------------------------------

    def expected_rounds(self) -> int | None:
        # seed + at most two rounds per iteration + one closing pass per candidate
        return 1 + 2 * max(0, int(self.config.iterations))

    def init(self, seeds: Sequence[Prompt]) -> OptimizerState:
        seed = seeds[0]
        return GepaState(pool=[seed], phase="baseline")

    def step(self, state: OptimizerState, view: EvalView) -> Decision:
        assert isinstance(state, GepaState)
        if state.phase == "baseline":
            decision = self._baseline_phase(state, view)
            if decision is not None:
                return decision
        if state.phase == "next":
            decision = self._next_phase(state)
            if decision is not None:
                return decision
        if state.phase == "parent_eval":
            decision = self._parent_eval_phase(state)
            if decision is not None:
                return decision
        if state.phase == "reflect":
            decision = self._reflect_phase(state)
            if decision is not None:
                return decision
        if state.phase == "child_eval":
            self._settle_child(state)
            state.phase = "next"
        if state.phase == "next":
            decision = self._next_phase(state)
            if decision is not None:
                return decision
        if state.phase == "parent_eval":
            decision = self._parent_eval_phase(state)
            if decision is not None:
                return decision
        if state.phase == "reflect":
            decision = self._reflect_phase(state)
            if decision is not None:
                return decision
        if state.phase == "final":
            decision = self._final_phase(state)
            if decision is not None:
                return decision
        return Decision("finish", best_id=self._declared_best(state))

    def _baseline_phase(self, state: GepaState, view: EvalView) -> Decision | None:
        seed = state.pool[0]
        if not view.evaluated(seed):
            return Decision("evaluate", prompts=(seed,))
        state.phase = "next"
        return None

    def _next_phase(self, state: GepaState) -> Decision | None:
        if state.iteration >= max(0, int(self.config.iterations)):
            state.phase = "final"
            return None
        parent = self._select_parent(state)
        ids = self._minibatch_ids(state)
        if not ids:
            state.phase = "final"
            return None
        state.pending_parent = parent.id
        state.pending_ids = ids
        state.parent_eval_attempts = 0
        state.phase = "parent_eval"
        missing = self._missing_ids(parent, ids)
        if missing:
            return Decision("evaluate", items=(WorkItem(parent, tuple(missing)),))
        state.phase = "reflect"
        return None

    def _parent_eval_phase(self, state: GepaState) -> Decision | None:
        parent = _find(state.pool, state.pending_parent)
        if parent is None:
            state.phase = "next"
            state.iteration += 1
            return Decision("propose")
        missing = self._missing_ids(parent, state.pending_ids)
        if missing and state.parent_eval_attempts < 1:
            state.parent_eval_attempts += 1
            return Decision("evaluate", items=(WorkItem(parent, tuple(missing)),))
        if missing:
            # outcomes still absent after a retry: reflect on the covered ids
            state.pending_ids = [sid for sid in state.pending_ids if sid not in set(missing)]
            if not state.pending_ids:
                state.phase = "next"
                state.iteration += 1
                return Decision("propose")
        state.phase = "reflect"
        return None

    def _reflect_phase(self, state: GepaState) -> Decision | None:
        parent = _find(state.pool, state.pending_parent)
        if parent is None:
            state.phase = "next"
            state.iteration += 1
            return Decision("propose")
        raw = self.generate([self._reflection_request(state, parent)], "generate")[0]
        proposal = _parse_proposal(raw)
        state.iteration += 1
        if not proposal:
            _log.debug("[gepa] iteration %d: unparsable reflection output", state.iteration)
            state.phase = "next"
            return Decision("propose")
        child = Prompt(proposal, metadata={"label": f"gepa:{state.iteration}"})
        if any(child.id == p.id for p in state.pool):
            state.phase = "next"
            return Decision("propose")
        state.pool.append(child)
        state.pending_child = child.id
        state.parent_scores = [
            s for sid in state.pending_ids if (s := self._score(parent, sid)) is not None
        ]
        state.phase = "child_eval"
        return Decision("evaluate", items=(WorkItem(child, tuple(state.pending_ids)),))

    def _settle_child(self, state: GepaState) -> None:
        child = _find(state.pool, state.pending_child)
        if child is None:
            return
        scores = [s for sid in state.pending_ids if (s := self._score(child, sid)) is not None]
        if self.config.acceptance == "improvement_or_equal":
            accepted = sum(scores) >= sum(state.parent_scores)
        else:
            accepted = sum(scores) > sum(state.parent_scores)
        if not accepted:
            state.pool = [p for p in state.pool if p.id != child.id]
        state.pending_child = None
        state.pending_ids = []

    def _final_phase(self, state: GepaState) -> Decision | None:
        items: list[WorkItem] = []
        for prompt in state.pool:
            missing = self._missing_ids(prompt, self.ctx.sample_ids)
            if missing:
                items.append(WorkItem(prompt, tuple(missing)))
        if items:
            return Decision("evaluate", items=tuple(items))
        state.phase = "done"
        return None

    def _declared_best(self, state: GepaState) -> str | None:
        best_id: str | None = None
        best_score = float("-inf")
        for prompt in state.pool:
            if not self._full_coverage(prompt):
                continue
            scores = [
                s for sid in self.ctx.sample_ids if (s := self._score(prompt, sid)) is not None
            ]
            if not scores:
                continue
            mean = sum(scores) / len(scores)
            if mean > best_score or (
                mean == best_score and (best_id is None or prompt.id < best_id)
            ):
                best_id, best_score = prompt.id, mean
        return best_id


def _find(pool: Sequence[Prompt], prompt_id: str | None) -> Prompt | None:
    if prompt_id is None:
        return None
    for prompt in pool:
        if prompt.id == prompt_id:
            return prompt
    return None


def _unique(ids: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for sid in ids:
        if sid not in seen:
            seen.add(sid)
            out.append(sid)
    return out


def _short_value(value: Any) -> str:
    text = str(value)
    return text if len(text) <= _MAX_VALUE_CHARS else text[:_MAX_VALUE_CHARS] + "…"


def _render_side_info(records: Sequence[Mapping[str, Any]]) -> str:
    parts: list[str] = []
    for index, record in enumerate(records, start=1):
        lines = [f"# Example {index}"]
        for key, value in record.items():
            lines.append(f"## {key}")
            if isinstance(value, Mapping):
                for sub_key, sub_value in value.items():
                    lines.append(f"### {sub_key}")
                    lines.append(str(sub_value))
            else:
                lines.append(str(value))
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def _parse_proposal(raw: str) -> str:
    """Reference ``ProposalAdapter`` semantics: a complete outer fenced block is
    authoritative (its first line is dropped when it is a fence info tag);
    otherwise the whole completion is the proposal with stray fences stripped."""
    text = raw.strip()
    # eyas's generation convention may wrap a proposal in OUT tags (the mock /
    # official prompt formats do); unwrap before fence handling — the content
    # itself stays multi-line
    if OUT_START in text:
        text = text.split(OUT_START, 1)[1]
        if OUT_END in text:
            text = text.split(OUT_END, 1)[0]
        text = text.strip()
    start, end = text.find("```"), text.rfind("```")
    if start + 3 < end:
        content = text[start + 3 : end]
        first, sep, rest = content.partition("\n")
        if sep and _FENCE_INFO_LINE.fullmatch(first.strip()):
            content = rest
        return content.strip()
    if text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    return text.strip()
