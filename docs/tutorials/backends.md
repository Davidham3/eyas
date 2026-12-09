# Inference backends

**What you'll learn:** the canonical request form, the registered inference backends and their config knobs, deployment sampling vs. algorithm-tier sampling, the evaluation record store, and how to add a backend of your own.

## The canonical request form

Every backend speaks the same canonical form, an ordered list of messages whose content is a sequence of typed parts:

```python
from eyas.backends.base import ChatRequest, ImagePart, TextPart, system_message, user_message

request = ChatRequest(
    messages=(
        system_message("You are a helpful assistant."),
        user_message(ImagePart(image="/data/images/a.jpg"), TextPart("What color is the square?")),
    ),
    request_id="a:identity",
)
```

`ImagePart` accepts a local path, a URL, or a preloaded `LoadedImage` payload. Template rendering is deliberately **not** part of this layer: the server applies the model's shipped chat template, and eyas sends the canonical messages over the OpenAI-compatible transport. One rendering authority is what keeps a local serve and a remote endpoint behaviorally identical for the same weights and template (greedy outputs were measured byte-identical across transports).

Responses are uniform too: `ChatResponse.text` is the clean answer (inline thinking is stripped into `reasoning` by the normalizing wrapper that sits in front of every engine), `finish_reason` records truncation/over-window events, and `usage` carries token counts.

## The two inference backends

| Name | What it is | Install | Typical use |
| --- | --- | --- | --- |
| `vllm` / `vllm-managed` | A supervised local `vllm serve` + the OpenAI-compatible client | `uv pip install "eyas[vllm]"` | Throughput runs on your own GPU |
| `openai` | OpenAI-compatible HTTP client | `uv pip install "eyas[api]"` | Any remote endpoint serving `/v1/chat/completions` |

Both shapes speak the same single transport: OpenAI-compatible HTTP, with rendering owned by the server. `vllm` is sugar for `vllm-managed` — the framework launches and supervises the serve process itself, then points the same client at it. The eyas process never imports vllm/torch/transformers; the heavy stack lives in the serve environment.

The registry carries one more entry beyond these two: `mock`, the framework's
scripted deterministic backend — the zero-GPU fixture the whole `tests/`
contract suite drives every task and strategy through (it is what the
contract-test sections of the custom-task and custom-method tutorials point
at). It ships in the wheel and is usable from a plain config; see the `mock`
section below.

### Managed local serve (`vllm` / `vllm-managed`)

```yaml
backend:
  name: vllm                          # sugar for vllm-managed
  params:
    model_path: /path/to/Qwen3.5-9B   # local checkpoint directory
    gpu_memory_utilization: 0.9       # declared; per-device sums <= 0.95
    max_inflight: 512                 # client-side concurrency window
    # max_model_len / max_num_seqs / max_num_batched_tokens / kv_cache_dtype
    # are derived per device unless declared here (see auto_size below)
    serve_args: []                    # raw `vllm serve` CLI passthrough
  sampling:
    temperature: 0.0
    max_new_tokens: 1024
```

- **The serve lifecycle is run-owned.** The framework launches `vllm serve` on a free port, gates readiness on `/v1/models` (fail-fast with the serve log tail on timeout or process death; `serve_timeout_sec`, default 1200, is the health budget), and tears the serve down at run end. Serve logs land in `<run_dir>/serve/`, and the live serve table is echoed into `result.json` and `status.json` (`serves`).
- **The memory budget is checked before launch.** A declared `gpu_memory_utilization` sharing one device must sum to ≤ 0.95 across managed serves — an over-budget config is refused at assembly, before any serve launches. `tp_size` and `device` (a `CUDA_VISIBLE_DEVICES` value) place the serve on multi-GPU machines.
- **`serve_args`** passes raw CLI flags straight to `vllm serve` (`--trust-remote-code`, `--limit-mm-per-prompt`, ...). Lists are replaced wholesale by config overrides, so a patch that touches `serve_args` restates the full list.
- `max_inflight` is the **client-side in-flight window**: requests slide in continuously, no batch barriers. Raise it until the serve saturates; the `EYAS_MAX_INFLIGHT` environment variable overrides it without touching the config (invalid values fail fast).
- `prefetch_workers > 0` optionally enables the framework's client-side image prefetch loader: images are read and decoded in worker processes and sent as base64 data URLs, so the request path never waits on disk. Videos always pass through as paths/URLs for the serve to fetch.
- **Sweeps reuse serves.** In `--spec`/`--matrix` mode (and `--config` mode with `--share-backends`) one supervisor serves the whole sweep: identical serve specs share one `vllm serve`, and every serve is stopped when the sweep ends. `eyas sweep --plan ... --parallel N` additionally overlaps N cells against that one serve.

### Device-adaptive sizing (`auto_size`)

`auto_size` is on by default: before the serve launches, the framework probes the
device (NVML, with a torch fallback), reads the checkpoint footprint from
`config.json` plus the safetensors index, and derives the serving values that a
different card would otherwise get wrong:

| Knob | How it is derived |
| --- | --- |
| `max_model_len` | min(checkpoint max position, the task's prompt/output bound, what the KV budget holds) |
| `max_num_seqs` | min(KV pool ÷ (max_model_len × KV per token), an SM-count ceiling: 512 on A100-class, 128 mid, 64 small) |
| `max_num_batched_tokens` | 80 GB cards 32768, 48 GB 16384, smaller 8192 |
| `kv_cache_dtype` | `fp8` when fp16 KV would fit fewer than half the target sequence width and the card supports fp8 KV (compute capability ≥ 8.9); otherwise `auto`, so vLLM keeps the checkpoint's dtype (vLLM's flash-attn path needs query and KV to match), with a note saying why fp8 was skipped |
| `gpu_memory_utilization` | 0.9, shrunk to the actually-free fraction when the card already carries other processes |
| `max_inflight` | the resolved `max_num_seqs`, until the calibration burst measures a better window (see below) |

Declarations always win, and a declaration that cannot fit on the card fails fast
with the number that does fit (e.g. "declared max_num_seqs=512 … at most
max_num_seqs=42 fit at max_model_len=8192 with fp8 KV"). Nothing is silently
clamped. Set `backend.params.auto_size: false` to get the old manual contract
then: every sizing value must be declared.

A run that sizes a managed serve (`vllm` / `vllm-managed`) with `auto_size`
on writes the outcome to `run_config.json` as `backend.resolved` — probed
device, checkpoint footprint, the resolved profile, and a `sources` map marking
each value `declared` or `derived` (plus calibration/step-down notes). That block
follows the config into the run directory and is the authoritative record of how
a run was served. The contract path — `auto_size: false`, and every non-managed
backend (`openai`, `mock`) — uses the declared values as-is: it runs no probe,
so no `resolved` block is written, and the config itself is the authoritative
record of how the run was served.

To see the derivation without starting a serve:

```bash
uv run eyas doctor --config configs/tutorial_textvqa_opro.yaml        # human summary
uv run eyas doctor --config configs/tutorial_textvqa_opro.yaml --json # machine-readable
uv run eyas doctor --config configs/tutorial_textvqa_opro.yaml --tune # + vllm bench sweep serve
```

**Calibration.** Once the serve is warm, the framework sends a short synthetic
burst (50 requests, 10–30 s) and records `rps`, `p50` and a recommended client
window. That window replaces the derived `max_inflight` only when the config did
not declare one, and the swap is recorded in `backend.resolved`. Disable it with
`backend.params.calibrate: false`.

**Startup ladder.** If CUDA-graph capture fails, the serve is relaunched once
with `--enforce-eager` and the degradation is recorded in the serve table. A
startup OOM / KV shortage is translated into the actionable number (lower
`max_num_seqs`, enable fp8 KV, or add a GPU or raise `tp_size`) instead of a raw
vLLM traceback. `VLLM_ENABLE_STARTUP_PLAN=1` is injected so repeat starts can
reuse vLLM's startup plan when model, config, card and version fingerprint match.

#### WSL2 and small GPUs

**WSL2:** vLLM 0.25 and later default to the V2 model runner, which requires CUDA
unified virtual addressing (UVA). WSL2's GPU paravirtualization does not expose UVA, so
the serve fails at startup with `RuntimeError: UVA is not available`. Export
`VLLM_USE_V2_MODEL_RUNNER=0` in the environment that runs eyas (the supervised serve
inherits it) to fall back to the V1 runner (same
results; slightly slower host-to-device staging). This is a vLLM variable, not an Eyas
one; native Linux is unaffected, and native Windows has no official vLLM build (its
WSL2/Docker path hits the same limitation).

**Small cards:** with `auto_size` on, the sizer fits the checkpoint into the free
fraction of the card and reports the values it chose; declare
`gpu_memory_utilization` lower when the card is shared with a desktop, and the KV
budget shrinks accordingly. Measured here: a 2B INT4 (compressed-tensors) model
over 74 pet images peaked at 7.4 of 8.2 GB and finished in 223 s; a 4B INT4 model
needs noticeably more headroom. If a declared value cannot fit, the error names
the value that can.

### OpenAI-compatible endpoints (`openai`)

```yaml
backend:
  name: openai
  params:
    base_url: https://your-endpoint.example.com/v1/
    model: qwen3.5-9b
    api_key_env: MY_ENDPOINT_KEY    # credentials come from the environment, never the config
    max_inflight: 16
    max_retries: 2
```

`api_key_env` names an environment variable holding the key: the backend fails fast at startup if it is unset, so secrets never land in configs or git. `extra_body` is the escape hatch for provider-specific request fields.

The fastest end-to-end path onto your own endpoint is the [Getting started](getting-started.md) config: save `tutorial_textvqa_opro.yaml`, keep its `openai` backend section, fill `base_url`/`model`, and export the key named in `api_key_env`. Per-machine values can ride `--set` (`--set backend.params.base_url=...`, `--set backend.params.model=...`). Repository checkouts also have the docs story's single-pass baseline pre-wired as the `textvqa/raw` cell's `openai` variant: `uv run eyas run --cell textvqa/raw --variant openai`, or `uv run eyas gen-configs --cell textvqa/raw --variant openai` to export it as a file (developer path).

With no endpoint in sight, the wheel ships a deterministic OpenAI-protocol stub for the demo shapes: `python -m eyas.tools.stub_openai --port 8000` (pure stdlib, bound to 127.0.0.1, same answer for same messages) answers the configs pinned to `http://localhost:8000/v1`.

### Scripted deterministic backend (`mock`)

The third registered backend needs no endpoint and no GPU and runs from a plain config: a fixed script of answers consumed in request order. Pair it with the built-in zero-data `demo_shapes` task for the zero-download demo shape — it is the same fixture the framework's contract suite drives every task and strategy through.

```yaml
backend:
  name: mock
  params:
    responses: ["red", "blue", "green", "yellow"]  # consumed in request order
    cycle: true          # default false: the run fails fast once the script is exhausted
```

What it can express: a constant answer script (`responses`), optionally looped
(`cycle: true`). What it cannot: per-request computed answers — the backend's
other constructor mode, a `responder(request, sampling, index) -> ChatResponse`
callable, has no YAML spelling (the config layer carries no dotted-path or
callable resolver), so a config-driven mock run answers every sample with the
same constants and scores degenerately by construction. Use it for loop
mechanics, demos and contract tests — not for numbers; when the demo should
speak the OpenAI protocol over real HTTP, the packaged stub above is the
closer analogue.

## Role routing: named backends per tier

A single-role run uses one backend for everything. Paper-faithful setups
often need the **optimizer** (or judge) to be a different model from the
one under test. Two optional sections express that without touching any
strategy code:

```yaml
backend:                      # the execution role (the model under test)
  name: vllm
  params:
    model_path: /models/Qwen3.5-9B
    gpu_memory_utilization: 0.5     # explicit and required for managed serves

backends:                     # named extra backends (any backend kind)
  opt:
    name: vllm
    params: {model_path: /models/Qwen3.5-2B, gpu_memory_utilization: 0.45}
  judge:
    name: openai
    params: {base_url: ..., model: ..., api_key_env: JUDGE_KEY}

routing:                      # tier -> named backend
  generate: opt               # OPRO instruction generation, APE sampling
  gradient: opt               # ProTeGi critiques/edits
  compare: judge              # SPO votes, LLM-judged games
```

Resolution rules:

- `backend` is always the reserved role `exec`; a `backends` entry named
  `exec` is refused at assembly.
- A tier with no `routing` entry rides `exec`. Evaluation traffic is
  untagged and **always** rides `exec` — routing moves optimizer/judge
  calls, never the measurement of the model under test.
- `routing` keys must be known tiers (`generate/evolve/gradient/synonym/compare`)
  and values must name a declared backend; both are validated fail-fast at
  assembly, before any serve launches.
- Deployment sampling stays global: `backend.sampling` applies to every
  role, and a `sampling` section on an aux backend is refused (aux roles
  inherit the deployment baseline; tier profiles still merge per call).
- The memory-budget rule covers **all** managed serves on a device, aux
  included: every `gpu_memory_utilization` is explicit, and the per-device
  declared sum must stay ≤ 0.95 or assembly fails fast.

Observability: the cost ledger keys are `role:tier` (e.g. `opt:generate`),
resolved from the same table the transport routes by; trace events carry
`role` and `tier` fields; `result.json` / `status.json` echo the routing
table (`{}` for single-role runs) next to the supervised-serve table, so
which model served which tier is recorded provenance, not folklore.

## Sampling semantics: deployment layer vs. algorithm tiers

`backend.sampling` sets **deployment-level** defaults (temperature, `max_new_tokens`, `top_p`, `top_k`, `repetition_penalty`, `seed`). The special three-state `thinking` flag (`None` = leave the server default, `True`/`False` = force on/off) controls reasoning-mode rendering.

Strategies that make optimizer-side generation calls (asking a model to propose or rewrite prompts) never hand-construct sampling configs. They call through a **tier name** (`generate`, `evolve`, `gradient`, ...) and the framework merges:

1. the **tier profile** from the config's `sampling_profiles` section, algorithm intent only (temperature, `top_p`, `max_new_tokens`);
2. **deployment fields** (`thinking`, `seed`, ...) always inherited from `backend.sampling`.

```yaml
sampling_profiles:
  generate: { temperature: 0.9, max_new_tokens: 512 }
  gradient: { temperature: 0.7, max_new_tokens: 1024 }
```

This is why a tier that forgot to set anything still respects your deployment defaults instead of silently reverting to server defaults, and why `thinking`/`seed` can never be overridden by algorithm code.

## The evaluation record store

In a run, requests and scores flow through the **Evaluator**, whose record store persists one durable record per (prompt, sample, split) (prediction plus scores), keyed by the prompt's content hash. A store hit short-circuits inference entirely; that is the checkpoint mechanism described in [Understanding results](understanding-results.md).

## Watching throughput

During large batches the scheduler emits `[batch.progress]` heartbeats (rate + ETA) and a `[batch.stall]` warning if 600 seconds pass with zero completions. A giant batch that is silently grinding is **healthy**: check for the heartbeat, not for console chatter. A watchdog terminates the process (`exit 99`) after 20 minutes of no activity at all, on the principle that a hung GPU job is worse than a dead one. Every threshold involved is tunable through the environment:

## Environment-variable reference

All knobs below are read from the process environment; unset means the listed default. The liveness defaults suit a local GPU engine. **Slow remote endpoints need a raised watchdog threshold** (a minutes-long remote round-trip is legitimate silence, not a hang; `EYAS_WATCHDOG_STALL_SEC=3600` is the typical remote-endpoint setting).

| Variable | Default | Effect |
| --- | --- | --- |
| `EYAS_WATCHDOG_STALL_SEC` | `1200` | Activity-watchdog threshold in seconds: no activity (engine interaction / batch completion) past it → hang diagnostics + `exit 99`. `<=0` disables the watchdog. Raise it for slow remote endpoints (e.g. `3600`). |
| `EYAS_DIAG_DIR` | `/tmp` | Directory for the watchdog's hang-diagnostics file (`eyas-watchdog-<pid>.log`, includes a full-thread stack snapshot). Read at call time — an `os.environ` set after import still takes effect; point it elsewhere when `/tmp` is not writable or not persisted. |
| `EYAS_BATCH_STALL_SEC` | `600` | Per-batch zero-progress alert: a dispatched batch with no new completion for this many seconds logs `[batch.stall]` (a warning, never a kill). `<=0` disables the alert. |
| `EYAS_BATCH_STALL_REPEAT_SEC` | `600` | Minimum interval between repeated `[batch.stall]` alerts for the same stall. |
| `EYAS_BATCH_WATCH_INTERVAL_SEC` | `30` | Poll interval of the zero-progress guard. |
| `EYAS_BATCH_PROGRESS_MIN_INTERVAL_SEC` | `60` | Time backstop for `[batch.progress]` heartbeats on batches of ≥500 requests: besides every 500th completion, a heartbeat is forced when this many seconds passed since the last one. `<=0` disables the backstop (pure count throttling). |
| `EYAS_MAX_INFLIGHT` | unset (config value) | Overrides `backend.params.max_inflight` for the inference backends without editing the config. Must be an integer ≥ 1; invalid values fail fast. |
| `EYAS_PROFILE` | unset | `1` turns on the phase profiler: each run appends epoch- and monotonic-stamped spans (`optimizer_step`, `eval_collect` / `eval_generate` / `eval_judge` / `eval_finalize`, `eval_round`, `final_eval`, `serve_launch`) to `<run_dir>/profile.jsonl`. Join it with a 1 Hz GPU sampler on `epoch` via `scripts/analyze_gpu_profile.py` ([Profiling a run](profiling.md)). |
| `EYAS_LOG_LEVEL` | `INFO` | Framework log level: `DEBUG` / `INFO` / `WARNING` / `ERROR` (case-insensitive); invalid values fail fast. `DEBUG` opens the phase-breadcrumb inventory (`[loop]`, `[eval]`, `[planner]`, `[prefetch]`, ...). |
| `EYAS_DATASET_ROOT` (fallback `DATASET_ROOT`) | unset | Root directory for named-dataset path resolution when a task config omits explicit `data_dir` / `images_dir`; `EYAS_DATASET_ROOT` wins over `DATASET_ROOT`. Explicit config paths always win over both. |

One more environment fact, not a user knob: the supervised serve inherits the eyas process environment, so vLLM variables you export reach it — e.g. `VLLM_USE_FLASHINFER_SAMPLER=0` in CUDA < 12.9 containers, where the flashinfer sampler's JIT fails. When `backend.params.device` is set, the supervisor injects `CUDA_VISIBLE_DEVICES` for the serve process.

## Adding your own backend

Implement the interface and register it:

```python
from collections.abc import Sequence

from eyas.backends.base import ChatRequest, ChatResponse, InferenceBackend, SamplingConfig
from eyas.registry import register_backend


@register_backend("myengine")
class MyBackend(InferenceBackend):
    async def agenerate(
        self, requests: Sequence[ChatRequest], sampling: SamplingConfig
    ) -> list[ChatResponse]:
        ...  # fan out, return one ChatResponse per request, in order

    def close(self) -> None:
        ...  # release engines/processes; optional — the run closes the backend after the loop
```

Rules of the road:

- Return responses **in input order**, one per request; never raise for a single bad request if the batch can continue: encode per-request failure in the response (that is what `finish_reason` is for).
- Route sync calls through the provided `generate()` helper: it uses the framework's process-resident event loop; calling `asyncio.run` yourself fights that loop.
- Bump the activity watchdog (`eyas.backends.supervisor` and the batch scheduler show the pattern) on every long-blocking interaction if you implement one.
- Verify backend-agnosticism: the same config with `name` swapped should produce statistically identical scores (the published benchmark's backend-consistency experiment is exactly this check).

The worked example is [`examples/plugin_backend/`](../../examples/plugin_backend/README.md) in a repository checkout: a third-party backend registered via the config `plugins` key (or entry points, for packaged plugins), with a runnable config and a CI test pinning the registration.

## Next steps

- [Reproducing the benchmark](benchmark.md): both backend shapes exercised on public datasets.
- [Custom tasks](custom-task.md) covers the other side of the request: what gets asked.
