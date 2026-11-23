"""Unified registration entry point for built-in components.

import eyas.builtin completes registration of all built-in components; third-party
plugins register via the entry_points group ``eyas.plugins`` and need no changes here.
"""

from __future__ import annotations

# Backends. The engine process imports no vllm/torch/transformers: "vllm" and
# "vllm-managed" are runtime sugar for a supervised `vllm serve` + OpenAI client
# (assembled in engine/runtime.py), not a registered in-process backend.
from eyas.backends import mock, openai_api

# Judges
from eyas.judges import exact_match, mcq_judge

# Tasks and protocols
from eyas.tasks import demo_shapes, kie, math_qa, mcq, mixed_mcq, protocol, video_mcq
from eyas.tasks import vqa as vqa_task
