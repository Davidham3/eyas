from __future__ import annotations

import json
from pathlib import Path

import pytest

from eyas.backends.probe import DeviceInfo
from eyas.cli import main

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "checkpoints"


def _write_cfg(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "cfg.yaml"
    path.write_text(body)
    return path


def _l20(_visible: str | None = None) -> list[DeviceInfo]:
    return [DeviceInfo(0, "NVIDIA L20", 48.0, 48.0, 92, (8, 9))]


def _cfg_text(model_dir: Path) -> str:
    return f"""backend:
  name: vllm
  params:
    model_path: {model_dir}
    gpu_memory_utilization: 0.9
    max_inflight: 512
"""


def test_doctor_prints_the_derived_profile(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setattr("eyas.backends.probe.probe_devices", _l20)
    cfg = _write_cfg(tmp_path, _cfg_text(FIXTURES / "q9b_bf16"))
    rc = main(["doctor", "--config", str(cfg)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "max_num_seqs=" in out
    assert "max_model_len=8192" in out
    assert "fp8" in out
    assert "sources" in out


def test_doctor_json_is_machine_readable(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setattr("eyas.backends.probe.probe_devices", _l20)
    cfg = _write_cfg(tmp_path, _cfg_text(FIXTURES / "q9b_bf16"))
    rc = main(["doctor", "--config", str(cfg), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert payload["device"]["name"] == "NVIDIA L20"
    assert payload["footprint"]["weight_bytes"] == 19_306_216_416
    assert payload["profile"]["max_model_len"] == 8192
    assert payload["profile"]["sources"]["max_model_len"] == "derived"


def test_doctor_requires_a_model_path(tmp_path: Path) -> None:
    cfg = _write_cfg(
        tmp_path,
        "backend:\n  name: vllm\n  params:\n    gpu_memory_utilization: 0.9\n",
    )
    with pytest.raises(SystemExit) as exc:
        main(["doctor", "--config", str(cfg)])
    assert exc.value.code == 2


def test_doctor_refuses_a_non_managed_backend(tmp_path: Path) -> None:
    cfg = _write_cfg(
        tmp_path,
        "backend:\n  name: openai\n  params:\n    base_url: 'http://x/v1/'\n",
    )
    with pytest.raises(SystemExit) as exc:
        main(["doctor", "--config", str(cfg)])
    assert exc.value.code == 2


def test_doctor_tune_runs_the_vllm_sweep(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setattr("eyas.backends.probe.probe_devices", _l20)
    calls: list[list[str]] = []

    class _Done:
        returncode = 0

    def _run(cmd, check=False):
        calls.append(cmd)
        return _Done()

    monkeypatch.setattr("eyas.cli.subprocess.run", _run)
    cfg = _write_cfg(tmp_path, _cfg_text(FIXTURES / "q9b_bf16"))
    rc = main(["doctor", "--config", str(cfg), "--tune"])
    out = capsys.readouterr().out
    assert rc == 0
    assert len(calls) == 1
    joined = " ".join(calls[0])
    assert "vllm bench sweep serve" in joined
    assert "--max-num-seqs" in joined
    assert "--max-model-len 8192" in joined
    assert "tune: exited 0" in out


def test_doctor_without_tune_starts_no_subprocess(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("eyas.backends.probe.probe_devices", _l20)

    def _boom(*args, **kwargs):
        raise AssertionError("doctor must not spawn anything without --tune")

    monkeypatch.setattr("eyas.cli.subprocess.run", _boom)
    cfg = _write_cfg(tmp_path, _cfg_text(FIXTURES / "q9b_bf16"))
    assert main(["doctor", "--config", str(cfg)]) == 0
