"""M3-T1: the demos declaration surface. ``task.params.demos`` is required
at the config boundary — declared zero (``n_shots: 0``) and omitted are two
different states, and assembly only accepts the former."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from eyas.backends.base import ChatRequest, system_message, user_message
from eyas.core.objective import Objective
from eyas.engine.runtime import _build_task
from eyas.registry import register_task
from eyas.tasks.base import Prediction, Sample, Task, Variant
from eyas.tasks.demos import DEFAULT_FORMAT, DemoSpec, parse_demos


@register_task("toy_demo_spec")
class ToyDemoSpec(Task):
    name = "toy_demo_spec"
    objectives = (Objective(key="accuracy"),)

    def load_split(self, split: str) -> Sequence[Sample]:
        return [Sample(id="q1", inputs={"question": "q1"}, references={"label": "cat"})]

    def build_request(self, prompt: str, sample: Sample, variant: Variant) -> ChatRequest:
        return ChatRequest(
            messages=(system_message(prompt), user_message(sample.inputs["question"]))
        )

    def parse_response(self, response, sample: Sample) -> Prediction:
        return Prediction(value=response.text.strip(), raw=response.text)

    def score(self, prediction: Prediction, sample: Sample) -> dict[str, float]:
        return {"accuracy": 1.0}


def test_missing_demos_declaration_refused():
    with pytest.raises(ValueError, match="demos"):
        _build_task({"name": "toy_demo_spec"})
    with pytest.raises(ValueError, match="demos"):
        _build_task({"name": "toy_demo_spec", "params": {}})


def test_zero_shots_is_a_valid_declaration():
    spec = parse_demos({"n_shots": 0})
    assert spec == DemoSpec(n_shots=0)
    task = _build_task({"name": "toy_demo_spec", "params": {"demos": {"n_shots": 0}}})
    assert task.demos == DemoSpec(n_shots=0)


def test_full_declaration_roundtrips():
    raw = {
        "n_shots": 2,
        "source": "train",
        "sampling": "stratified",
        "order": "seeded_shuffle",
        "format": "Q: {input}\nA: {answer}",
    }
    task = _build_task({"name": "toy_demo_spec", "params": {"demos": raw}})
    assert task.demos == DemoSpec(
        n_shots=2,
        source="train",
        sampling="stratified",
        order="seeded_shuffle",
        format="Q: {input}\nA: {answer}",
    )


def test_non_train_source_refused():
    for source in ("test", "val", "selection"):
        with pytest.raises(ValueError, match="train"):
            parse_demos({"n_shots": 1, "source": source})


def test_unknown_sampling_or_order_refused():
    with pytest.raises(ValueError, match="sampling"):
        parse_demos({"n_shots": 1, "sampling": "magic"})
    with pytest.raises(ValueError, match="order"):
        parse_demos({"n_shots": 1, "order": "head"})


def test_format_placeholders_required():
    with pytest.raises(ValueError, match="format"):
        parse_demos({"n_shots": 1, "format": "Input: {input}"})
    with pytest.raises(ValueError, match="format"):
        parse_demos({"n_shots": 1, "format": "Output: {answer}"})
    assert "{input}" in DEFAULT_FORMAT and "{answer}" in DEFAULT_FORMAT


def test_bad_n_shots_refused():
    for bad in (-1, "2", 1.5, True):
        with pytest.raises(ValueError, match="n_shots"):
            parse_demos({"n_shots": bad})
    with pytest.raises(ValueError, match="n_shots"):
        parse_demos({})


def test_unknown_demos_keys_refused():
    with pytest.raises(ValueError, match="n_shot"):
        parse_demos({"n_shots": 0, "n_shot": 2})
