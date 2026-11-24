from __future__ import annotations

import random
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from eyas.backends.base import ChatRequest, ChatResponse, Part
from eyas.core.objective import Objective
from eyas.tasks.demos import DemoSpec


@dataclass(frozen=True)
class Sample:
    """A single evaluation sample. inputs / references are open mappings,
    interpreted by the concrete Task."""

    id: str
    inputs: Mapping[str, Any]  # {"question": ..., "choices": [...], "image": path, ...}
    references: Mapping[str, Any]  # {"label": ...}


@dataclass(frozen=True)
class Variant:
    """A variant enumerated by the evaluation protocol. The id follows the
    protocol's convention (e.g. "identity" / "shift_2")."""

    id: str
    index: int = 0


@dataclass
class Prediction:
    """Result of the Task's deterministic parsing. value=None means parsing
    failed; the judge takes over as fallback."""

    value: Any | None
    raw: str


class Task(ABC):
    """Task abstraction: data loading + request building + response parsing + scoring.

    The Task is unaware of inference backends and caching; the evaluation
    protocol (variant enumeration) is handled by VariantProtocol, while
    Task.build_request only renders (prompt, sample, variant) into a request.
    """

    name: ClassVar[str]
    objectives: ClassVar[tuple[Objective, ...]] = ()
    # Not a ClassVar: tasks may override it per instance via constructor args (e.g. a per-instance category template)
    default_prompt: str = "Answer the question about the image."
    # Injected by config assembly (_build_task); direct construction may leave
    # it None (no demos declaration, no demo block).
    demos: DemoSpec | None = None
    demo_samples: tuple[Sample, ...] = ()

    @abstractmethod
    def load_split(self, split: str) -> Sequence[Sample]: ...

    @abstractmethod
    def build_request(self, prompt: str, sample: Sample, variant: Variant) -> ChatRequest: ...

    @abstractmethod
    def parse_response(self, response: ChatResponse, sample: Sample) -> Prediction: ...

    @abstractmethod
    def score(self, prediction: Prediction, sample: Sample) -> dict[str, float]: ...

    def demo_media_parts(self, sample: Sample) -> Sequence[Part]:
        """Media a few-shot demo may attach for this sample (few-shot induction)."""
        return ()

    def _refuse_unrendered_demos(self) -> None:
        """Tasks without a demo render contract refuse shots loudly instead
        of silently dropping them (declared zero still passes)."""
        if self.demos is not None and self.demos.n_shots > 0:
            raise RuntimeError(
                f"task {self.name!r} does not render demos yet (declare demos n_shots: 0)"
            )

    def prepare_demos(self, seed: int, exclude_ids: frozenset[str]) -> None:
        """Draw the demo block at assembly: pool = source split minus every
        scored sample id. Same seed + same exclusion -> same sequence."""
        spec = self.demos
        if spec is None or spec.n_shots == 0:
            self.demo_samples = ()
            return
        pool = [s for s in self.load_split(spec.source) if s.id not in exclude_ids]
        if len(pool) < spec.n_shots:
            raise RuntimeError(
                f"task {self.name!r}: leak-free pool has {len(pool)} samples, "
                f"need n_shots={spec.n_shots} (scoring windows leave too few "
                f"{spec.source} samples; use a held-out eval split)"
            )
        rng = random.Random(seed)
        if spec.sampling == "stratified":
            groups: dict[str, list[Sample]] = {}
            for s in pool:
                groups.setdefault(str(s.references["label"]), []).append(s)
            for label in groups:
                rng.shuffle(groups[label])
            chosen: list[Sample] = []
            labels = sorted(groups)
            while len(chosen) < spec.n_shots:
                for label in labels:
                    if groups[label] and len(chosen) < spec.n_shots:
                        chosen.append(groups[label].pop())
        else:
            chosen = rng.sample(pool, spec.n_shots)
        rng.shuffle(chosen)
        self.demo_samples = tuple(chosen)
