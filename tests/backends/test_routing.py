"""RoutingBackend unit contract (M2-T1, zero GPU): the tier contextvar is the
only seam (M0.2 proof). Untagged traffic rides exec; tagged traffic rides the
routed role; an unrouted tier falls back to exec. Strategy/evaluator code is
not visible to any of this."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

import pytest

from eyas.backends.base import (
    ChatRequest,
    ChatResponse,
    InferenceBackend,
    SamplingConfig,
    user_message,
)
from eyas.backends.mock import ScriptedMockBackend
from eyas.backends.routing import RoutingBackend, current_tier, tier_context


def _req(text: str = "q") -> ChatRequest:
    return ChatRequest(messages=(user_message(text),))


def _run(backend: InferenceBackend, requests: Sequence[ChatRequest]) -> list[ChatResponse]:
    return asyncio.run(backend.agenerate(requests, SamplingConfig()))


def _pair() -> tuple[ScriptedMockBackend, ScriptedMockBackend, RoutingBackend]:
    exec_mock = ScriptedMockBackend(responses=["cat"], cycle=True)
    opt_mock = ScriptedMockBackend(responses=["Classify with care."], cycle=True)
    return (
        exec_mock,
        opt_mock,
        RoutingBackend({"exec": exec_mock, "opt": opt_mock}, {"generate": "opt"}),
    )


def test_untagged_traffic_rides_exec() -> None:
    exec_mock, opt_mock, routing = _pair()
    _run(routing, [_req()])
    assert exec_mock.call_count == 1
    assert opt_mock.call_count == 0


def test_tagged_tier_rides_routed_backend() -> None:
    exec_mock, opt_mock, routing = _pair()
    with tier_context("generate"):
        _run(routing, [_req("Propose a better instruction.")])
    assert current_tier.get() is None  # the seam resets on exit
    assert opt_mock.call_count == 1
    assert exec_mock.call_count == 0
    assert "Propose a better instruction." in opt_mock.recorded_requests[0][0]


def test_unrouted_tier_falls_back_to_exec() -> None:
    exec_mock, opt_mock, routing = _pair()
    with tier_context("evolve"):
        _run(routing, [_req()])
    assert exec_mock.call_count == 1
    assert opt_mock.call_count == 0


def test_unknown_routing_value_refused() -> None:
    exec_mock, opt_mock, _ = _pair()
    with pytest.raises(ValueError, match="ghost"):
        RoutingBackend({"exec": exec_mock, "opt": opt_mock}, {"generate": "ghost"})


def test_exec_key_required() -> None:
    mock = ScriptedMockBackend(responses=["x"], cycle=True)
    with pytest.raises(ValueError, match="exec"):
        RoutingBackend({"opt": mock}, {})


def test_close_closes_every_backend() -> None:
    class Closable(InferenceBackend):
        name = "closable"

        def __init__(self) -> None:
            self.closed = False

        async def agenerate(
            self, requests: Sequence[ChatRequest], sampling: SamplingConfig
        ) -> list[ChatResponse]:
            return []

        def close(self) -> None:
            self.closed = True

    exec_mock, opt_mock = Closable(), Closable()
    RoutingBackend({"exec": exec_mock, "opt": opt_mock}, {}).close()
    assert exec_mock.closed and opt_mock.closed


def test_resource_bounds_delegate_to_exec() -> None:
    # the planner's over-window / image-cap guards arm off the exec backend:
    # eval traffic rides exec, so its bounds are the ones that must survive
    class Bounded(InferenceBackend):
        name = "bounded"
        context_window = 4096
        max_images = 2

        async def agenerate(
            self, requests: Sequence[ChatRequest], sampling: SamplingConfig
        ) -> list[ChatResponse]:
            return []

    routing = RoutingBackend({"exec": Bounded(), "opt": ScriptedMockBackend(responses=["x"])}, {})
    assert routing.context_window == 4096
    assert routing.max_images == 2
