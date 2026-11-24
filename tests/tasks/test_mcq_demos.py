"""M3-T3: the mcq render contract — demos are media+text pairs before the
query; zero-shot stays byte-identical; tasks without a render contract
refuse shots instead of silently dropping them."""

from __future__ import annotations

import pytest

from eyas.backends.base import ImagePart, TextPart
from eyas.tasks.base import Sample, Variant
from eyas.tasks.demos import DemoSpec
from eyas.tasks.kie import KieTask
from eyas.tasks.math_qa import MathQaTask
from eyas.tasks.mcq import McqTask
from eyas.tasks.mixed_mcq import MixedMcqTask
from eyas.tasks.video_mcq import VideoMcqTask
from eyas.tasks.vqa import VqaTask

CHOICES = ["cat", "dog"]


def _samples() -> list[Sample]:
    return [
        Sample(
            id="d1",
            inputs={"question": "What animal?", "choices": CHOICES, "image": "/img/d1.jpg"},
            references={"label": "cat"},
        ),
        Sample(
            id="d2",
            inputs={"question": "Which pet?", "choices": CHOICES, "image": "/img/d2.jpg"},
            references={"label": "dog"},
        ),
        Sample(
            id="q1",
            inputs={"question": "Target?", "choices": CHOICES, "image": "/img/q1.jpg"},
            references={"label": "cat"},
        ),
    ]


def _mcq(n_shots: int, sampling: str = "uniform", **kwargs) -> McqTask:
    task = McqTask(samples=_samples(), **kwargs)
    task.demos = DemoSpec(n_shots=n_shots, sampling=sampling)
    task.prepare_demos(seed=0, exclude_ids=frozenset({"q1"}))
    return task


def test_mcq_demo_request_structure():
    task = _mcq(1)
    req = task.build_request("Classify the animal.", _samples()[2], Variant("identity"))
    parts = list(req.messages[0].content)
    assert len(parts) == 4
    demo_media, demo_text, query_media, query_text = parts
    assert isinstance(demo_media, ImagePart) and demo_media.image in ("/img/d1.jpg", "/img/d2.jpg")
    assert isinstance(demo_text, TextPart)
    assert demo_text.text.startswith("Input: ")
    assert "\nOutput: " in demo_text.text
    assert isinstance(query_media, ImagePart) and query_media.image == "/img/q1.jpg"
    assert isinstance(query_text, TextPart)
    assert query_text.text == "Classify the animal.\nChoices: ['cat', 'dog']"
    assert req.request_id == "q1:identity"


def test_mcq_demo_input_carries_question_and_choices():
    task = _mcq(2, sampling="stratified")
    req = task.build_request("Classify.", _samples()[2], Variant("identity"))
    texts = [p.text for p in req.messages[0].content if isinstance(p, TextPart)]
    assert len(texts) == 3  # two demo texts + query text
    for demo_text in texts[:2]:
        assert "Choices: ['cat', 'dog']" in demo_text
    outputs = [t.rsplit("Output: ", 1)[1] for t in texts[:2]]
    assert set(outputs) == {"cat", "dog"}


@pytest.mark.parametrize(
    "kwargs,prompt",
    [
        ({}, "Classify the animal."),
        ({"raw_template": True}, "Pick {choices} for {image}."),
        ({"instruction_pos": "Q_begin"}, "Classify the animal."),
        ({"target_image_suffix": True}, "Classify the animal."),
        ({"assistant_prefix": "Let's think step by step."}, "Classify the animal."),
    ],
)
def test_zero_shots_byte_identical(kwargs, prompt):
    declared = _mcq(0, **kwargs)
    undeclared = McqTask(samples=_samples(), **kwargs)
    sample = _samples()[2]
    assert declared.build_request(prompt, sample, Variant("identity")) == undeclared.build_request(
        prompt, sample, Variant("identity")
    )


def test_stratified_one_shot_per_class():
    task = _mcq(2, sampling="stratified")
    assert {s.references["label"] for s in task.demo_samples} == {"cat", "dog"}
    req = task.build_request("Classify.", _samples()[2], Variant("identity"))
    parts = list(req.messages[0].content)
    assert len(parts) == 6  # 2 x (media + text) + query media + query text
    media = [p for p in parts if isinstance(p, ImagePart)]
    assert [m.image for m in media] == [s.inputs["image"] for s in task.demo_samples] + [
        "/img/q1.jpg"
    ]
    for demo, part in zip(
        task.demo_samples, [p for p in parts if isinstance(p, TextPart)][:2], strict=True
    ):
        assert part.text.endswith(f"Output: {demo.references['label']}")


def test_raw_template_demos_precede_template():
    task = _mcq(1, raw_template=True)
    req = task.build_request("Pick {choices} for {image}.", _samples()[2], Variant("identity"))
    parts = list(req.messages[0].content)
    assert isinstance(parts[0], ImagePart) and parts[0].image != "/img/q1.jpg"
    assert isinstance(parts[1], TextPart) and parts[1].text.startswith("Input: ")
    # {image} sits mid-template: the query media follows the template text
    assert isinstance(parts[2], TextPart) and parts[2].text.startswith("Pick ")
    assert isinstance(parts[3], ImagePart) and parts[3].image == "/img/q1.jpg"


def _unsupported_tasks() -> list:
    rich = Sample(
        id="s1",
        inputs={
            "question": "q",
            "choices": CHOICES,
            "image": "/img/s1.jpg",
            "video": "/vid/s1.mp4",
            "fields": ["total"],
        },
        references={"label": "cat", "answer": "42"},
    )
    return [
        MathQaTask(samples=[rich]),
        VqaTask(samples=[rich]),
        KieTask(samples=[rich]),
        VideoMcqTask(samples=[rich]),
        MixedMcqTask(samples=[rich]),
    ]


@pytest.mark.parametrize("task", _unsupported_tasks(), ids=lambda t: t.name)
def test_unsupported_task_refuses_shots(task):
    task.demos = DemoSpec(n_shots=1)
    sample = task.load_split("train")[0]
    with pytest.raises(RuntimeError, match="does not render demos yet"):
        task.build_request("p", sample, Variant("identity"))
    task.demos = DemoSpec(n_shots=0)
    task.build_request("p", sample, Variant("identity"))  # declared zero passes
