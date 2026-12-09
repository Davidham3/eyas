# Getting started

**What you'll learn:** what problem Eyas solves, how to install it, and how to walk the docs' flagship story end to end: optimize a TextVQA prompt with OPRO against any OpenAI-compatible endpoint and measure a real lift on a held-out test split.

## What is automatic prompt optimization?

Large multimodal models are prompt-sensitive: the wording of an instruction can move accuracy on a fine-grained classification, an entity-extraction task or a video question by several points, and hand-tuning prompts is slow, task-specific, and hard to reproduce. **Automatic prompt optimization (APO)** treats the prompt itself as the thing to be trained: start from a seed prompt, generate candidate rewrites, score them on a validation split, keep what works, and repeat. Eyas runs that loop on multimodal tasks, where "scoring a prompt" means rendering it into hundreds of text/image/video requests and applying task metrics. How the loop is organized internally is the [contract-driven design note](../10-architecture.md)'s job; here you just run it.

## 1. Install

Eyas requires **Python: core 3.12–3.14; vLLM extra verified on 3.12**. Install it into your
environment with [uv](https://docs.astral.sh/uv/) (`pip install` works too):

```bash
uv venv && source .venv/bin/activate   # create and enter a virtualenv (Windows: .venv\Scripts\activate)
uv pip install "eyas[api,prepare]"   # the story path: HTTP client + dataset prep
```

The story on this page talks to an OpenAI-compatible endpoint and builds its data with
`uv run eyas prepare`, so it needs both extras. Extras compose; to instead run the model
on your own GPU (a supervised local `vllm serve`):

| Install | What you get | Notes |
| --- | --- | --- |
| `uv pip install "eyas[vllm]"` | Managed local `vllm serve` + HTTP client | Recommended default for own-GPU runs; brings its own torch/transformers into the serve environment |
| `uv pip install "eyas[api]"` | OpenAI-compatible HTTP client | Lightest option; rendering happens server-side |
| `uv pip install "eyas[prepare]"` | `eyas prepare` dataset download/convert | Needed once per dataset; heavy reader stack (datasets, pyarrow) |

Every command below runs `uv run eyas` (drop the `uv run` prefix if `eyas` is already on your
PATH). You do not need a checkout for the published benchmark cells: `eyas run --cell
<dataset>/<method>` assembles one from the spec shipped inside the package (`--dry-run`
previews it offline) — see Step 2 of the [benchmark tutorial](benchmark.md). Working on
Eyas itself — editing source, or reading `configs/` and `examples/` — starts from a git
checkout with `uv sync`; see [CONTRIBUTING](https://github.com/Davidham3/eyas/blob/main/CONTRIBUTING.md).

## 2. One command to data

The story task is TextVQA, scene-text visual question answering, scored rule-based against ten human answers per question (no LLM judge). One command builds the exact splits every config on this page points at:

```bash
uv run eyas prepare --dataset textvqa
```

Honest size note: this streams the labeled validation split of `lmms-lab/TextVQA` (3 parquet shards of ~310 MB each with embedded images, measured ~7 min at 2.2 MB/s via the public mirror) and writes out only the sampled slice: seeded train 100 / val 30 / test 100 questions land under `datasets/tutorial/textvqa/`, with zero image overlap across splits.

## 3. The config — the whole secret is two lines

Save this as `tutorial_textvqa_opro.yaml`. It is the story cell (TextVQA × OPRO, rounds=4)
in inline form; a repository checkout can regenerate the same file from `src/eyas/spec` with
`uv run eyas gen-configs --cell textvqa/opro --variant openai` (developer path — the spec stays the
source). `base_url`/`model` are placeholders: point them at your endpoint via
`--set backend.params.base_url=... --set backend.params.model=...` (API key via the
environment variable named in `api_key_env`).

```yaml
run:
  name: tutorial_textvqa_opro_openai
  seed: 42
  final_eval:
    split: test

task:
  name: vqa
  params:
    data_dir: datasets/tutorial/textvqa/data
    images_dir: datasets/tutorial/textvqa/images
    demos:
      n_shots: 0

backend:
  name: openai
  params:
    base_url: http://localhost:8000/v1
    model: qwen3.5-9b
    api_key_env: EYAS_DOC_STUB_KEY
    max_inflight: 16
  sampling:
    thinking: false

protocol:
  name: identity

eval_model:
  name: absolute

budget:
  name: flat
  params: {}  # FlatBudget is parameterless: every candidate, full split (explicit pin)

strategy:
  name: opro
  params:
    rounds: 4
```

Everything outside the `backend` section is the experiment setup, dissected line by line on the [Your first optimization](first-optimization.md) page. The connection to your model is two lines: `base_url` and `api_key_env`. Any OpenAI-compatible endpoint works: a self-hosted vLLM or SGLang server, or a hosted service whose URL ends in `/v1`. `api_key_env` names the *environment variable* holding your key (`export EYAS_DOC_STUB_KEY=<your-key>`); the key itself never enters configs or git, and the backend fails fast at startup if the variable is unset. The saved file pins `http://localhost:8000/v1` and `qwen3.5-9b` as placeholders; point them at your endpoint without editing the file:

```text
--set backend.params.base_url=https://api.example.com/v1 --set backend.params.model=<your-served-model-name>
```

## 4. Run the story

Baseline first: `raw` scores the seed prompt once, so you know what you started from. Same
endpoint, same splits, one strategy swap (`--set strategy.params={}` clears OPRO's `rounds`
knob, which `raw` does not take):

```bash
uv run eyas run --config tutorial_textvqa_opro.yaml --set strategy.name=raw --set strategy.params={}
```

Then the optimization:

```bash
uv run eyas run --config tutorial_textvqa_opro.yaml
```

Each run writes a self-contained run directory under `outputs/<run.name>/<timestamp>/` (`result.json`, `checkpoint.json`, `status.json`, `framework.log`).

## 5. What the run prints

The optimization rounds stream as bare console lines. From the seed-42 run of the command above:

```text
round 1/400: 100 reqs in 10.94s eta≈43.74s
round 2/400: 400 reqs in 49.33s eta≈90.40s
round 3/400: 400 reqs in 42.16s eta≈68.28s
round 4/400: 400 reqs in 42.53s eta≈36.24s
round 5/400: 400 reqs in 42.68s eta≈0.00s
```

Five lines, one full loop: the first scores the seed prompt on the 100-sample train split; the next four are OPRO's propose-and-score rounds, each proposing 4 new candidates, and every candidate is scored on the full train split, which is where the 400 requests per round come from. The trace above is an illustrative reference run of exactly the two commands above: your round timings and request counts depend on your endpoint, and the measured numbers in the next section come from the bench board, not from replaying this trace.

## 6. The ending

### What the optimizer changed

The seed prompt (input to the loop, verbatim):

```text
Answer the question about the target image with a short factual phrase (one to five words).
```

An example winner from a reference run (seed 42, verbatim):

```text
Extract the precise fact from the image and reply with only that exact value, limited to one to five words.
```

Same contract, tightened: the winner forbids the sentence-framing that costs soft-match points and keeps the length band, so the model's answers get terse enough to match the human annotations the scorer compares against.

### The lift

The published measurement of this method is on the [bench board](../08-bench-benchmark.md): TextVQA test split (n = 250), mean ± σ over the fixed seeds 42/43/44, Qwen3.5-9B, current engine.

| Method | test accuracy | Δ vs raw (pp) |
| --- | --- | --- |
| raw | 0.772 ± 0.002 | — |
| opro | **0.815 ± 0.014** | +4.3 |

Your walkthrough above optimizes on the 100-question train split and reports on its own n=100 test split, so its absolute numbers will differ from the board's. Read every number as mean ± σ: even at n = 250, a four-round search on a 248-question train split carries a seed-level spread of ≈1.4 pp on this method, which is why the table quotes three-seed means. The best cell on this column is evoprompt (0.859 ± 0.003, +8.7 pp); it works the same answer-format channel with a population instead of a score trajectory.

### The bill

On the bench board the 4-round OPRO loop costs 3,968 requests (3,158,760 prompt tokens, 33,213 completion tokens) on the 9B column, against one 248-request train pass for the raw baseline. TextVQA scoring is rule-based, so there is no judge channel to bill. The board carries every per-cell cost line (judge channel included wherever a task has one), and your own run's accounting is in its `result.json` — see [understanding results](understanding-results.md).

## 7. No endpoint yet?

You can still take the story exactly as written: the trace, the prompts and the bench numbers are all above; come back with a key and type the two commands.

To execute a complete loop today — zero downloads, zero keys, zero GPU — start the deterministic OpenAI-protocol stub that ships inside the package (pure stdlib, nothing extra to install) in one terminal:

```bash
python -m eyas.tools.stub_openai --port 8000
```

It binds 127.0.0.1 only and answers every request reproducibly, so any config
pinned to `http://localhost:8000/v1` runs against it as written — the
[guided tour](guided-tour.md) and its built-in synthetic `demo_shapes` task
first of all. `Ctrl-C` ends the server.

## Next steps

- [Your first optimization](first-optimization.md): dissect this page's config line by line and see what the strategy and the managed loop each do per round.
- [Guided tour](guided-tour.md): live state, every artifact, seeds and crash recovery.
- [Understanding results](understanding-results.md): what is inside `result.json`, how caching and resume work.
- [Methods](../methods.md): compare the shipped strategies and pick one.
- [Reproducing the benchmark](benchmark.md): the full published study.
