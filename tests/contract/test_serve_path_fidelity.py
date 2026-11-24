"""Serve-path fidelity contract (M1-T6, zero GPU).

The 0.2.0 RULING made OpenAI-compatible HTTP the single transport: the serve
applies the model's shipped chat template, eyas sends canonical messages.
Measured evidence behind the flip: the M0.3 transport audit (biz
docs/plans/2026-11-23-eyas-evolution; eyas a242c0c + biz 58db732) — 40/40
byte-identical greedy outputs across the in-process and serve transports
(Qwen3.5-2B, vllm 0.29.0, temperature=0, seed=42, thinking=False,
max_new_tokens=256).

These tests pin the client-side half of that contract as explicit goldens:
the exact request payload the serve receives (message order, media bytes,
sampling fields, thinking tri-state) and the exact launch command the
supervisor builds from the shipped spec surface. The server-side half
(template bytes) is pinned by tests/configs/test_renderer_goldens.py.
"""

from __future__ import annotations

import asyncio
import base64
import json
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from eyas.backends.base import (
    ChatRequest,
    ImagePart,
    SamplingConfig,
    TextPart,
    system_message,
    user_message,
)
from eyas.backends.openai_api import OpenAIBackend
from eyas.backends.supervisor import ServeSupervisor
from eyas.engine.runtime import _parse_managed_params
from tests.backends.test_supervisor import SpawnRecorder

_IMAGE_BYTES = b"\x89PNG\r\n\x1a\nfidelity-contract-bytes"
_IMAGE_URL = "data:image/png;base64," + base64.b64encode(_IMAGE_BYTES).decode("ascii")


def _backend(**kwargs: Any) -> OpenAIBackend:
    return OpenAIBackend(base_url="http://127.0.0.1:8123/v1/", model="Qwen3.5-2B", **kwargs)


def test_greedy_payload_golden(tmp_path: Path) -> None:
    """The M0.3 audit request shape, byte-for-byte: system+user order, image
    bytes as a data URL ahead of the text part, greedy sampling pins, thinking
    explicitly off. Whole-dict equality — an added or dropped field fails."""
    image = tmp_path / "img.png"
    image.write_bytes(_IMAGE_BYTES)
    request = ChatRequest(
        messages=(
            system_message("You are a helpful assistant."),
            user_message(ImagePart(image=str(image)), TextPart("Classify the animal.")),
        ),
        request_id="f1",
    )
    sampling = SamplingConfig(temperature=0.0, max_new_tokens=256, seed=42, thinking=False)
    payload = _backend().prepare([request], sampling)[0]
    assert payload == {
        "model": "Qwen3.5-2B",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": _IMAGE_URL}},
                    {"type": "text", "text": "Classify the animal."},
                ],
            },
        ],
        "temperature": 0.0,
        "max_tokens": 256,
        "seed": 42,
        "chat_template_kwargs": {"enable_thinking": False},
    }


@pytest.mark.parametrize(
    ("thinking", "expected"),
    [
        (None, None),  # server default: the field is absent, never null
        (True, {"enable_thinking": True}),
        (False, {"enable_thinking": False}),
    ],
    ids=["none-omitted", "true-explicit", "false-explicit"],
)
def test_thinking_tristate_contract(thinking: bool | None, expected: dict | None) -> None:
    payload = _backend().prepare(
        [ChatRequest(messages=(user_message("q"),))], SamplingConfig(thinking=thinking)
    )[0]
    if expected is None:
        assert "chat_template_kwargs" not in payload
    else:
        assert payload["chat_template_kwargs"] == expected


def test_local_image_bytes_reach_the_server_not_the_path(tmp_path: Path) -> None:
    """End-to-end through agenerate: the wire body carries the file's bytes as
    a data URL; the client-local path never appears (the serve cannot read it)."""
    import httpx

    image = tmp_path / "img.png"
    image.write_bytes(_IMAGE_BYTES)
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "cmpl-f",
                "choices": [
                    {"message": {"role": "assistant", "content": "cat"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
            },
        )

    backend = _backend(transport=httpx.MockTransport(handler))
    request = ChatRequest(messages=(user_message(ImagePart(image=str(image)), "q"),))
    responses = asyncio.run(backend.agenerate([request], SamplingConfig()))
    assert responses[0].text == "cat"
    url = bodies[0]["messages"][0]["content"][0]["image_url"]["url"]
    assert url == _IMAGE_URL
    assert str(image) not in json.dumps(bodies[0])


def test_shipped_spec_launch_command_golden(tmp_path: Path) -> None:
    """Spec surface -> supervisor command interlock: the shipped defaults.yaml
    backend params parse into a ServeSpec whose launch command is the T1
    golden prefix plus the shipped serve_args verbatim; the remainder is
    exactly the client-side surface."""
    defaults = yaml.safe_load(
        (
            Path(__file__).resolve().parents[2] / "src" / "eyas" / "spec" / "defaults.yaml"
        ).read_text()
    )
    spec, client_params, timeout = _parse_managed_params(defaults["backend"]["params"])
    assert client_params == {"max_inflight": 512}
    assert timeout == 1200.0

    spawn = SpawnRecorder()
    supervisor = ServeSupervisor(tmp_path, spawn=spawn, probe=lambda url: True, poll_sec=0.01)
    try:
        serve = supervisor.ensure(spec)
        assert spawn.calls[0]["cmd"] == [
            sys.executable,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            spec.model_path,
            "--served-model-name",
            Path(spec.model_path).name,
            "--port",
            str(serve.port),
            "--gpu-memory-utilization",
            "0.9",
            "--tensor-parallel-size",
            "1",
            *spec.serve_args,
        ]
        assert spec.serve_args == (
            "--enforce-eager",
            "--no-enable-prefix-caching",
            "--max-num-batched-tokens",
            "16384",
            "--max-num-seqs",
            "512",
        )
    finally:
        supervisor.stop_all()
