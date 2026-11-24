"""M3-T4: cache identity rides the store namespace (RFC correction 1).

The cache key is (prompt_id, sample_id, split) and prompt_id hashes only
the prompt text — same prompt + different demos would poison a shared
cache_dir. The namespace carries the demos identity instead: declaration
plus the drawn demo ids (the draw is a function of seed + exclusions).
Zero-shot keeps the legacy "default" namespace: its requests are
byte-identical, so existing caches stay valid.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

from eyas.backends.base import ChatRequest, system_message, user_message
from eyas.core.objective import Objective
from eyas.engine.runtime import run_experiment
from eyas.registry import register_task
from eyas.tasks.base import Prediction, Sample, Task, Variant

_TRAIN = [
    Sample(
        id=f"d{i}",
        inputs={"question": f"d{i}"},
        references={"label": "cat" if i % 2 == 0 else "dog"},
    )
    for i in range(4)
]
_TEST = [
    Sample(id=f"q{i}", inputs={"question": f"q{i}"}, references={"label": "cat"}) for i in range(2)
]


@register_task("toy_demo_cache")
class ToyDemoCache(Task):
    name = "toy_demo_cache"
    objectives = (Objective(key="accuracy"),)
    default_prompt = "Classify the animal."

    def load_split(self, split: str) -> Sequence[Sample]:
        return {"train": _TRAIN, "test": _TEST}[split]

    def build_request(self, prompt: str, sample: Sample, variant: Variant) -> ChatRequest:
        return ChatRequest(
            messages=(system_message(prompt), user_message(sample.inputs["question"]))
        )

    def parse_response(self, response, sample: Sample) -> Prediction:
        return Prediction(value=response.text.strip(), raw=response.text)

    def score(self, prediction: Prediction, sample: Sample) -> dict[str, float]:
        return {"accuracy": 1.0 if prediction.value == sample.references["label"] else 0.0}


def _run(tmp_path, name: str, demos: dict, cache_dir, seed: int = 0) -> int:
    cfg = {
        "run": {"name": name, "seed": seed, "cache_dir": str(cache_dir), "eval_split": "test"},
        "task": {"name": "toy_demo_cache", "params": {"demos": demos}},
        "protocol": {"name": "identity"},
        "backend": {"name": "mock", "params": {"responses": ["cat"], "cycle": True}},
        "eval_model": {"name": "absolute"},
        "budget": {"name": "flat"},
        "strategy": {"name": "raw", "seeds": ["Classify the animal."]},
    }
    out = tmp_path / name
    run_experiment(cfg, output_dir=out)
    payload = json.loads((out / "result.json").read_text(encoding="utf-8"))
    return payload["total_cost"]["requests"]


def test_different_demos_never_share_cache(tmp_path):
    import sqlite3

    cache = tmp_path / "shared"
    assert _run(tmp_path, "a1", {"n_shots": 1}, cache) == 2
    # same prompt text, same cache_dir, different declaration: full re-eval
    assert _run(tmp_path, "b2", {"n_shots": 2}, cache) == 2
    with sqlite3.connect(cache) as conn:
        namespaces = {r[0] for r in conn.execute("SELECT DISTINCT namespace FROM outcomes")}
    assert len(namespaces) == 2
    assert all(ns.startswith("demos:") for ns in namespaces)


def test_same_demos_reuse_cache(tmp_path):
    cache = tmp_path / "shared"
    assert _run(tmp_path, "a1", {"n_shots": 1}, cache) == 2
    assert _run(tmp_path, "a1_again", {"n_shots": 1}, cache) == 0


def test_same_declaration_different_seed_never_shares_cache(tmp_path):
    cache = tmp_path / "shared"
    assert _run(tmp_path, "s0", {"n_shots": 2}, cache, seed=0) == 2
    # the draw is seed-dependent: same declaration, different demo block
    assert _run(tmp_path, "s1", {"n_shots": 2}, cache, seed=1) == 2


def test_zero_shot_keeps_legacy_namespace(tmp_path):
    import sqlite3

    cache = tmp_path / "shared.sqlite3"
    assert _run(tmp_path, "z", {"n_shots": 0}, cache) == 2
    with sqlite3.connect(cache) as conn:
        rows = conn.execute("SELECT DISTINCT namespace FROM outcomes").fetchall()
    assert rows == [("default",)]
    assert _run(tmp_path, "z_again", {"n_shots": 0}, cache) == 0
