"""M0.3 migration audit (RFC 0.2.0 §E.3): in-process VllmBackend vs vllm serve +
OpenAIBackend, same prompts, greedy decoding, text and image.

Divergence is a MEASUREMENT, not a failure: the compare phase always reports and
prints M03_AUDIT_DONE; only a crashed phase fails the job. Three passes decompose
the sources: text_batch / text_single (batch-invariance within one transport) and
image_batch (vision path). Phases run as separate processes so the in-process
engine is fully gone before vllm serve starts (orchestrated by
eyas_biz/dev/scripts/dlc_m03_audit.sh):

    python m03_transport_audit.py --phase a --model-path DIR --images-dir DIR --out-dir DIR
    python m03_transport_audit.py --phase b --base-url URL --served-model NAME --images-dir DIR --out-dir DIR
    python m03_transport_audit.py --phase compare --out-dir DIR
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from eyas.backends.base import (
    ChatRequest,
    ImagePart,
    InferenceBackend,
    Message,
    SamplingConfig,
    TextPart,
    system_message,
)
from eyas.backends.scheduling import run_sync

SAMPLING = SamplingConfig(temperature=0.0, max_new_tokens=256, seed=42, thinking=False)
CONTEXT_LENGTH = 32768
# matched to the serve flags in dlc_m03_audit.sh — engine configuration is held
# constant so the audit isolates the transport, not the launch flags
ENGINE_KWARGS: dict[str, Any] = {
    "enforce_eager": True,
    "enable_prefix_caching": False,
    "max_num_batched_tokens": 16384,
    "max_num_seqs": 512,
}

TEXT_PROMPTS: list[tuple[str, str | None]] = [
    ("What is the capital of France? Answer with one word.", None),
    (
        "Classify the sentiment of this review as positive or negative: 'The food was cold and the service was slow.' Answer with one word.",
        None,
    ),
    ("List the first five prime numbers, comma-separated, nothing else.", None),
    ("Translate to French: 'The cat sleeps on the mat.' Output only the translation.", None),
    (
        "A farmer has 17 sheep. All but 9 run away. How many sheep are left? Think step by step, then give the final number on the last line.",
        None,
    ),
    ("Write a two-line rhyming couplet about the sea.", None),
    (
        "Extract the person's name from this sentence and output nothing else: 'Dr. Alice Zhang presented the findings on Tuesday.'",
        None,
    ),
    (
        "Output a JSON object with keys 'animal' and 'legs' for a spider. Output only the JSON.",
        None,
    ),
    ("Which is larger, 0.9 or 0.11? Answer with the number only.", None),
    (
        "Summarize in one sentence: 'The quick brown fox jumps over the lazy dog. The dog barks once and goes back to sleep.'",
        None,
    ),
    ("What language is this: 'Bonjour, comment allez-vous?' Answer with one word.", None),
    ("Continue the sequence: 2, 4, 8, 16, ... Give the next three numbers, comma-separated.", None),
    ("Is a tomato a fruit or a vegetable botanically? Answer with one word.", None),
    (
        "Rewrite formally: 'hey can u send me the file asap'. Output only the rewrite.",
        "You are a precise editor.",
    ),
    (
        "Name the odd one out: apple, banana, carrot, pear. Answer with one word.",
        "You are a careful classifier. Answer with exactly one word.",
    ),
    ("Explain in exactly three sentences why the sky appears blue.", "You are a physics tutor."),
]

IMAGE_QUESTION = "What animal is in this image? Answer with one word."
N_IMAGES = 8


def build_corpus(images_dir: Path) -> dict[str, list[ChatRequest]]:
    text_requests = []
    for i, (prompt, system) in enumerate(TEXT_PROMPTS):
        messages = []
        if system is not None:
            messages.append(system_message(system))
        messages.append(Message(role="user", content=(TextPart(prompt),)))
        text_requests.append(ChatRequest(messages=tuple(messages), request_id=f"t{i:02d}"))
    images = sorted(
        p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if len(images) < N_IMAGES:
        raise SystemExit(f"need >= {N_IMAGES} images under {images_dir}, found {len(images)}")
    image_requests = [
        ChatRequest(
            messages=(Message(role="user", content=(ImagePart(str(p)), TextPart(IMAGE_QUESTION))),),
            request_id=f"i{i:02d}",
        )
        for i, p in enumerate(images[:N_IMAGES])
    ]
    return {"text": text_requests, "image": image_requests}


def collect(backend: InferenceBackend, corpus: dict[str, list[ChatRequest]]) -> dict[str, Any]:
    passes: dict[str, list[dict[str, Any]]] = {}

    def record(pass_name: str, requests: list[ChatRequest], responses: list) -> None:
        passes.setdefault(pass_name, []).extend(
            {
                "request_id": req.request_id,
                "text": resp.text,
                "finish_reason": resp.finish_reason,
                "usage": resp.usage,
            }
            for req, resp in zip(requests, responses, strict=True)
        )

    record("text_batch", corpus["text"], run_sync(backend.agenerate(corpus["text"], SAMPLING)))
    for req in corpus["text"]:
        record("text_single", [req], run_sync(backend.agenerate([req], SAMPLING)))
    record("image_batch", corpus["image"], run_sync(backend.agenerate(corpus["image"], SAMPLING)))
    return passes


def phase_a(args: argparse.Namespace) -> None:
    import vllm

    from eyas.backends.vllm import VllmBackend

    backend = VllmBackend(
        args.model_path,
        context_length=CONTEXT_LENGTH,
        profile={"type": "hf_template", "thinking_kwarg": "enable_thinking"},
        engine_kwargs=dict(ENGINE_KWARGS),
    )
    corpus = build_corpus(Path(args.images_dir))
    try:
        passes = collect(backend, corpus)
    finally:
        backend.close()
    write_phase(args.out_dir, "a", "vllm_inprocess", vllm.__version__, passes)


def phase_b(args: argparse.Namespace) -> None:
    import vllm

    from eyas.backends.openai_api import OpenAIBackend

    backend = OpenAIBackend(
        args.base_url,
        args.served_model,
        api_key_env="EYAS_API_KEY",
        context_window=CONTEXT_LENGTH,
    )
    corpus = build_corpus(Path(args.images_dir))
    try:
        passes = collect(backend, corpus)
    finally:
        backend.close()
    write_phase(args.out_dir, "b", "openai_http", vllm.__version__, passes)


def write_phase(
    out_dir: Path, phase: str, transport: str, vllm_version: str, passes: dict[str, Any]
) -> None:
    payload = {
        "phase": phase,
        "transport": transport,
        "vllm_version": vllm_version,
        "sampling": asdict(SAMPLING),
        "engine_kwargs": ENGINE_KWARGS,
        "passes": passes,
    }
    path = out_dir / f"phase_{phase}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[m03] wrote {path}")


def first_divergence(a: str, b: str) -> int | None:
    if a == b:
        return None
    for i, (ca, cb) in enumerate(zip(a, b, strict=False)):
        if ca != cb:
            return i
    return min(len(a), len(b))


def phase_compare(args: argparse.Namespace) -> None:
    a = json.loads((args.out_dir / "phase_a.json").read_text(encoding="utf-8"))
    b = json.loads((args.out_dir / "phase_b.json").read_text(encoding="utf-8"))
    report: dict[str, Any] = {
        "vllm_version_a": a["vllm_version"],
        "vllm_version_b": b["vllm_version"],
        "sampling": a["sampling"],
        "passes": {},
    }
    lines = [
        "# M0.3 transport migration audit",
        "",
        f"vllm {a['vllm_version']} | sampling {json.dumps(a['sampling'])}",
        "",
        "| pass | n | exact text match | finish_reason match |",
        "|---|---|---|---|",
    ]
    for name in ("text_batch", "text_single", "image_batch"):
        ra = {r["request_id"]: r for r in a["passes"][name]}
        rb = {r["request_id"]: r for r in b["passes"][name]}
        assert ra.keys() == rb.keys(), f"corpus drift in pass {name}"
        details = []
        n_exact = n_finish = 0
        for rid in sorted(ra):
            exact = ra[rid]["text"] == rb[rid]["text"]
            finish = ra[rid]["finish_reason"] == rb[rid]["finish_reason"]
            n_exact += exact
            n_finish += finish
            details.append(
                {
                    "request_id": rid,
                    "exact_match": exact,
                    "first_divergence_char": first_divergence(ra[rid]["text"], rb[rid]["text"]),
                    "finish_reason_a": ra[rid]["finish_reason"],
                    "finish_reason_b": rb[rid]["finish_reason"],
                    "text_a": ra[rid]["text"],
                    "text_b": rb[rid]["text"],
                }
            )
        n = len(ra)
        report["passes"][name] = {
            "n": n,
            "exact_matches": n_exact,
            "finish_matches": n_finish,
            "details": details,
        }
        lines.append(f"| {name} | {n} | {n_exact}/{n} | {n_finish}/{n} |")
    # within-transport batch effect: same prompts, batched vs one-at-a-time
    for phase, data in (("a", a), ("b", b)):
        batch = {r["request_id"]: r["text"] for r in data["passes"]["text_batch"]}
        single = {r["request_id"]: r["text"] for r in data["passes"]["text_single"]}
        same = sum(batch[k] == single[k] for k in batch)
        report[f"batch_vs_single_{phase}"] = {"n": len(batch), "exact_matches": same}
        lines.append("")
        lines.append(f"batch-vs-single within transport {phase}: {same}/{len(batch)} exact")
    (args.out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("M03_AUDIT_DONE")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["a", "b", "compare"], required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-path")
    parser.add_argument("--images-dir")
    parser.add_argument("--base-url")
    parser.add_argument("--served-model")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.phase == "a":
        phase_a(args)
    elif args.phase == "b":
        phase_b(args)
    else:
        phase_compare(args)


if __name__ == "__main__":
    main()
