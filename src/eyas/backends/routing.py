"""Role routing at the transport layer (M2, RFC §A.2).

The tier name does not ride on ChatRequest (M0.2 finding): Strategy.generate
sets it into ``current_tier`` around the call — the single seam — and the
RoutingBackend reads it here, one layer below the strategy/evaluator contract.
Untagged traffic (the evaluator's deployment-sampling calls) rides ``exec``;
a tagged tier rides ``routing[tier]`` when mapped, else falls back to ``exec``.
Precedent for the contextvar shape: runtime/trace.py's ``_trace_labels``.
"""

from __future__ import annotations

import contextvars
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

from eyas.backends.base import ChatRequest, ChatResponse, InferenceBackend, SamplingConfig

__all__ = ["RoutingBackend", "current_tier", "tier_context"]

_current_tier: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "eyas_current_tier", default=None
)
current_tier = _current_tier


@contextmanager
def tier_context(tier: str) -> Iterator[None]:
    token = _current_tier.set(tier)
    try:
        yield
    finally:
        _current_tier.reset(token)


class RoutingBackend(InferenceBackend):
    """tier -> role -> client table. ``backends`` must carry the reserved
    ``exec`` key (the model under test); ``routing`` values must name a key
    of ``backends`` (refused at construction, not at request time)."""

    name = "routing"

    def __init__(self, backends: dict[str, InferenceBackend], routing: dict[str, str]) -> None:
        if "exec" not in backends:
            raise ValueError("routing backends must include the reserved 'exec' key")
        unknown = sorted(set(routing.values()) - set(backends))
        if unknown:
            raise ValueError(
                f"routing targets unknown backend(s) {unknown}; declared: {sorted(backends)}"
            )
        self.backends = backends
        self.routing = dict(routing)
        # The exec backend is the model under test: the routing table is fixed
        # at construction, so its planner bounds are copied here (a live
        # property cannot override the base class's writable attributes).
        self.context_window = backends["exec"].context_window
        self.max_images = backends["exec"].max_images

    async def agenerate(
        self, requests: Sequence[ChatRequest], sampling: SamplingConfig
    ) -> list[ChatResponse]:
        tier = _current_tier.get()
        role = self.routing.get(tier, "exec") if tier is not None else "exec"
        return await self.backends[role].agenerate(requests, sampling)

    def close(self) -> None:
        for backend in self.backends.values():
            backend.close()
