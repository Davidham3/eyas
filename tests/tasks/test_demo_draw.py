"""M3-T2: the demo draw — seed-reproducible, label-balanced, and disjoint
from every scoring window at the sample-id level (measurement validity)."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from eyas.backends.base import ChatRequest, system_message, user_message
from eyas.core.objective import Objective
from eyas.engine.runtime import build_context_from_config
from eyas.registry import register_task
from eyas.tasks.base import Prediction, Sample, Task, Variant
from eyas.tasks.demos import DemoSpec

_TRAIN = [
    Sample(
        id=f"tr{i}",
        inputs={"question": f"tr{i}"},
        references={"label": "cat" if i % 2 == 0 else "dog"},
    )
    for i in range(8)
]
_TEST = [
    Sample(id=f"te{i}", inputs={"question": f"te{i}"}, references={"label": "cat"})
    for i in range(2)
]
_VAL = [
    Sample(id=f"va{i}", inputs={"question": f"va{i}"}, references={"label": "dog"})
    for i in range(2)
]


@register_task("toy_demo_draw")
class ToyDemoDraw(Task):
    name = "toy_demo_draw"
    objectives = (Objective(key="accuracy"),)

    def load_split(self, split: str) -> Sequence[Sample]:
        return {"train": _TRAIN, "test": _TEST, "val": _VAL}[split]

    def build_request(self, prompt: str, sample: Sample, variant: Variant) -> ChatRequest:
        return ChatRequest(
            messages=(system_message(prompt), user_message(sample.inputs["question"]))
        )

    def parse_response(self, response, sample: Sample) -> Prediction:
        return Prediction(value=response.text.strip(), raw=response.text)

    def score(self, prediction: Prediction, sample: Sample) -> dict[str, float]:
        return {"accuracy": 1.0}


def _task(n_shots: int, sampling: str = "uniform") -> ToyDemoDraw:
    task = ToyDemoDraw()
    task.demos = DemoSpec(n_shots=n_shots, sampling=sampling)
    return task


def test_demos_disjoint_from_scoring_windows():
    task = _task(4)
    exclude = frozenset(s.id for s in _TEST + _VAL) | {"tr0", "tr1"}
    task.prepare_demos(seed=0, exclude_ids=exclude)
    assert len(task.demo_samples) == 4
    assert {s.id for s in task.demo_samples} & exclude == set()


def test_empty_leak_free_pool_fails_fast():
    task = _task(1)
    with pytest.raises(RuntimeError, match="leak-free"):
        task.prepare_demos(seed=0, exclude_ids=frozenset(s.id for s in _TRAIN))


def test_draw_is_seed_reproducible():
    a, b, c = _task(4), _task(4), _task(4)
    a.prepare_demos(seed=7, exclude_ids=frozenset())
    b.prepare_demos(seed=7, exclude_ids=frozenset())
    c.prepare_demos(seed=8, exclude_ids=frozenset())
    assert a.demo_samples == b.demo_samples
    assert a.demo_samples != c.demo_samples


def test_stratified_balances_labels():
    task = _task(4, sampling="stratified")
    task.prepare_demos(seed=0, exclude_ids=frozenset())
    labels = [s.references["label"] for s in task.demo_samples]
    assert labels.count("cat") == 2 and labels.count("dog") == 2


def test_zero_shots_draws_nothing():
    task = _task(0)
    task.prepare_demos(seed=0, exclude_ids=frozenset())
    assert task.demo_samples == ()


def test_over_draw_refused():
    task = _task(20)
    with pytest.raises(RuntimeError, match="leak-free pool"):
        task.prepare_demos(seed=0, exclude_ids=frozenset())


def _cfg(demos: dict, **run_extra) -> dict:
    return {
        "run": {"name": "demo_draw", "seed": 0, **run_extra},
        "task": {"name": "toy_demo_draw", "params": {"demos": demos}},
        "protocol": {"name": "identity"},
        "backend": {"name": "mock", "params": {"responses": ["cat"], "cycle": True}},
        "eval_model": {"name": "absolute"},
        "budget": {"name": "flat"},
        "strategy": {"name": "raw", "params": {}},
    }


def test_assembly_excludes_both_scoring_windows():
    cfg = _cfg({"n_shots": 2}, eval_split="test", final_eval={"split": "val"})
    ctx = build_context_from_config(cfg)
    ids = {s.id for s in ctx.task.demo_samples}
    assert len(ids) == 2
    assert ids & {s.id for s in _TEST + _VAL} == set()


def test_assembly_default_eval_split_train_fails_fast():
    # eval_split defaults to train: with n_shots > 0 the whole demo pool is
    # scored, so assembly must refuse rather than leak answers into prompts.
    with pytest.raises(RuntimeError, match="leak-free"):
        build_context_from_config(_cfg({"n_shots": 1}))
