def test_version():
    import eyas

    assert eyas.__version__


def test_version_matches_installed_metadata():
    import importlib.metadata

    import eyas

    assert eyas.__version__ == importlib.metadata.version("eyas")


def test_builtin_components_registered():
    import eyas.builtin  # noqa: F401
    from eyas import registry

    assert "mock" in registry.registered("backend")
    assert "identity" in registry.registered("protocol")
    assert "exact_match" in registry.registered("judge")
    assert "demo_shapes" in registry.registered("task")
    # the in-process vllm backend is gone: "vllm"/"vllm-managed" are runtime
    # sugar for a supervised serve, not registry backends
    assert "vllm" not in registry.registered("backend")
    assert "openai" in registry.registered("backend")


def test_engine_imports_and_runs_without_vllm_torch_transformers(tmp_path):
    """Dependency split (RULING): the engine process must import and run a
    full mock experiment with vllm / torch / transformers hard-blocked. A
    subprocess isolates sys.modules so the block cannot leak into the suite."""
    import subprocess
    import sys

    script = """
import sys
for name in ("vllm", "torch", "transformers"):
    sys.modules[name] = None  # any `import name` now raises ImportError

import eyas.builtin  # noqa: F401  — registration must not pull the engine stack
from eyas.engine.runtime import run_experiment
from eyas.registry import register_task
from eyas.tasks.base import Task, Sample, Prediction, Variant
from eyas.backends.base import ChatRequest, ChatResponse, system_message, user_message
from eyas.core.objective import Objective


@register_task("toy_depsplit")
class ToyDepSplit(Task):
    name = "toy_depsplit"
    objectives = (Objective(key="accuracy"),)
    default_prompt = "Classify the animal."

    def load_split(self, split):
        return [Sample(id="q1", inputs={"question": "q1"}, references={"label": "cat"})]

    def build_request(self, prompt, sample, variant):
        return ChatRequest(
            messages=(system_message(prompt), user_message(sample.inputs["question"]))
        )

    def parse_response(self, response, sample):
        return Prediction(value=response.text.strip(), raw=response.text)

    def score(self, prediction, sample):
        return {"accuracy": 1.0 if prediction.value == sample.references["label"] else 0.0}


cfg = {
    "run": {"name": "depsplit", "seed": 0},
    "task": {"name": "toy_depsplit", "params": {"demos": {"n_shots": 0}}},
    "protocol": {"name": "identity"},
    "backend": {"name": "mock", "params": {"responses": ["cat"], "cycle": True}},
    "eval_model": {"name": "absolute"},
    "budget": {"name": "flat"},
    "strategy": {"name": "raw", "params": {}},
}
result = run_experiment(cfg, output_dir=sys.argv[1])
assert result.best is not None and result.best.scores["accuracy"] == 1.0
print("DEPSPLIT_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path / "run")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "DEPSPLIT_OK" in proc.stdout


def test_cli_list(capsys):
    from eyas.cli import main

    assert main(["list"]) == 0
    out = capsys.readouterr().out
    assert "hill_climb" in out
