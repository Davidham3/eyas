"""Contract tests for the packaged stdlib stub OpenAI server the docs tutorials
run against: response shape, cross-instance determinism, localhost-only
binding, 404 on unknown paths, the ``python -m`` launch path the docs teach,
and its stdlib-only dependency surface (a pip user with just ``eyas[api]`` must
be able to run it)."""

from __future__ import annotations

import ast
import queue
import re
import socket
import subprocess
import sys
import threading
from pathlib import Path

import httpx
import pytest

from eyas.tools.stub_openai import StubOpenAIServer, stub_answer

REPO = Path(__file__).resolve().parents[2]

MESSAGES = [
    {"role": "system", "content": "Answer the multiple-choice question."},
    {
        "role": "user",
        "content": "Which color is the sky?\nA) green\nB) blue\nC) red\n",
    },
]


@pytest.fixture
def server():
    srv = StubOpenAIServer()
    base = srv.start()
    yield srv, base
    srv.stop()


def _post(base: str, messages: list[dict]) -> dict:
    resp = httpx.post(f"{base}/chat/completions", json={"messages": messages}, timeout=10)
    assert resp.status_code == 200
    return resp.json()


def test_chat_completion_shape_and_determinism(server):
    srv, base = server
    body = _post(base, MESSAGES)
    content = body["choices"][0]["message"]["content"]
    assert isinstance(content, str) and content
    assert body["choices"][0]["finish_reason"] == "stop"
    usage = body["usage"]
    assert set(usage) >= {"prompt_tokens", "completion_tokens", "total_tokens"}
    assert all(isinstance(usage[k], int) for k in usage)
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    assert srv.request_count == 1

    again = _post(base, MESSAGES)
    assert again["choices"][0]["message"]["content"] == content
    assert srv.request_count == 2


def test_same_request_same_answer_across_servers():
    assert stub_answer(MESSAGES) == stub_answer(MESSAGES)
    srv1, srv2 = StubOpenAIServer(), StubOpenAIServer()
    base1, base2 = srv1.start(), srv2.start()
    try:
        c1 = _post(base1, MESSAGES)["choices"][0]["message"]["content"]
        c2 = _post(base2, MESSAGES)["choices"][0]["message"]["content"]
        assert c1 == c2 == stub_answer(MESSAGES)
    finally:
        srv1.stop()
        srv2.stop()


def test_server_serves_only_on_localhost(server):
    srv, base = server
    assert base.startswith("http://127.0.0.1:")
    # a non-loopback local address must refuse the connection
    local_ip = socket.gethostbyname(socket.gethostname())
    if local_ip != "127.0.0.1":
        port = srv.port
        with pytest.raises(OSError):
            with socket.create_connection((local_ip, port), timeout=2):
                pass


def test_unknown_path_is_404(server):
    _, base = server
    resp = httpx.get(f"{base}/nope", timeout=10)
    assert resp.status_code == 404


def test_non_dict_body_and_bad_content_length_are_400(server):
    _, base = server
    # a JSON body that parses to a list (not a dict) must 400, not raise in the handler
    resp = httpx.post(f"{base}/chat/completions", json=[1, 2], timeout=10)
    assert resp.status_code == 400
    # a non-numeric Content-Length header must 400 as well (raw socket: httpx forbids
    # overriding the header itself, so we frame the request by hand)
    host, port = (
        base[len("http://") :].split("/")[0].split(":")[0],
        int(base.rsplit(":", 1)[1].split("/")[0]),
    )
    raw = (
        b"POST /v1/chat/completions HTTP/1.1\r\n"
        b"Host: 127.0.0.1\r\n"
        b"Content-Length: not-a-number\r\n"
        b"\r\n"
    )
    with socket.create_connection((host, port), timeout=10) as sock:
        sock.sendall(raw)
        status_line = sock.makefile("rb").readline()
    assert b"400" in status_line


# --- packaged-shape contract: the wheel ships this module, stdlib-only, and
# the documented `python -m` launch form really serves (stranger gate, 2026-12-09:
# the stub was test-tree-only, so the docs' "no endpoint" story was unreachable
# for pip users) ---


def _launch(*args: str) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _first_line(proc: subprocess.Popen, timeout: float = 30.0) -> str:
    """Read the stub's first stdout line without hanging on a dead process."""
    lines: queue.Queue[str] = queue.Queue()
    threading.Thread(target=lambda: lines.put(proc.stdout.readline()), daemon=True).start()
    try:
        line = lines.get(timeout=timeout)
    except queue.Empty as exc:
        proc.kill()
        raise AssertionError(f"stub printed no URL within {timeout}s") from exc
    if not line:
        raise AssertionError(f"stub exited early:\n{proc.stderr.read()}")
    return line.strip()


def _shutdown(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


def test_module_ships_inside_the_package():
    import eyas.tools.stub_openai as mod

    parts = Path(mod.__file__).resolve().parts
    assert parts[-3:] == ("eyas", "tools", "stub_openai.py")


def test_python_m_serves_chat_completions_on_an_ephemeral_port():
    proc = _launch("-m", "eyas.tools.stub_openai")
    try:
        base = _first_line(proc)
        assert base.startswith("http://127.0.0.1:") and base.endswith("/v1")
        content = _post(base, MESSAGES)["choices"][0]["message"]["content"]
        assert content == stub_answer(MESSAGES)  # determinism holds across processes
    finally:
        _shutdown(proc)


def test_documented_launch_command_is_launchable():
    """Every ``python -m eyas.tools.stub_openai --port N`` the docs print is
    executed verbatim (only the interpreter and the fixed docs port are
    substituted — the suite never binds a fixed port)."""
    doc_paths = [REPO / "README.md", *sorted((REPO / "docs" / "tutorials").glob("*.md"))]
    commands = set()
    for path in doc_paths:
        commands.update(
            re.findall(
                r"python -m (eyas\.tools\.stub_openai --port \d+)", path.read_text(encoding="utf-8")
            )
        )
    assert commands, "the docs must teach the packaged stub launch command verbatim"
    for command in sorted(commands):
        with socket.socket() as probe:  # ephemeral stand-in for the docs' fixed port
            probe.bind(("127.0.0.1", 0))
            free_port = probe.getsockname()[1]
        args = command.split()
        args[args.index("--port") + 1] = str(free_port)
        proc = _launch("-m", *args)
        try:
            base = _first_line(proc)
            assert base == f"http://127.0.0.1:{free_port}/v1"
            _post(base, MESSAGES)
        finally:
            _shutdown(proc)


def test_stub_module_imports_only_the_stdlib():
    """The zero-endpoint demo promise is 'installs with eyas[api] and runs':
    every module the stub imports (at any depth, including inside functions)
    must be stdlib."""
    import eyas.tools.stub_openai as mod

    tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imported.add(node.module.split(".")[0])
    non_stdlib = sorted(imported - sys.stdlib_module_names)
    assert non_stdlib == []
