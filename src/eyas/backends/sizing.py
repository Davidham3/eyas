"""Preflight sizing: derive a serving profile from device + model footprint.

The rules follow the device-adaptive design's §3.2–3.3: explicit declarations
always win, a declaration that cannot fit fails fast with the number that does,
and everything else is derived from the KV budget on the probed card. Nothing
here knows model names — only the checkpoint metadata and the device numbers.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "ModelFootprint",
    "ServingProfile",
    "SizingConflict",
    "read_footprint",
    "size_serving",
]

GIB = 1024**3

_FP8_MIN_CAPABILITY = (8, 9)
_RESERVE_MIN_BYTES = 2 * GIB
_RESERVE_FRACTION = 0.08
_DEFAULT_UTILIZATION = 0.9
_BATCHED_TIERS = ((60.0, 32768), (40.0, 16384))
_BATCHED_SMALL = 8192

_DTYPE_BYTES = {
    "bfloat16": 2,
    "bf16": 2,
    "float16": 2,
    "fp16": 2,
    "float32": 4,
    "fp32": 4,
    "float8": 1,
    "fp8": 1,
}


@dataclass(frozen=True)
class ModelFootprint:
    weight_bytes: int
    layers: int
    kv_heads: int
    head_dim: int
    max_position: int
    quantization: str | None
    kv_bytes_per_token: int
    source: str


@dataclass(frozen=True)
class ServingProfile:
    gpu_memory_utilization: float
    max_model_len: int
    max_num_seqs: int
    max_num_batched_tokens: int
    tp_size: int
    kv_cache_dtype: str
    max_inflight: int
    cell_parallel: int
    sources: dict[str, str]
    kv_pool_bytes: int = 0
    notes: tuple[str, ...] = field(default_factory=tuple)


class SizingConflict(ValueError):
    """A declared value cannot be served on this device.

    ``available`` is the concrete number the configuration can serve, so a CLI
    can print it without re-deriving the arithmetic.
    """

    def __init__(self, message: str, *, available: int | None = None) -> None:
        super().__init__(message)
        self.available = available


def read_footprint(model_path: str | Path) -> ModelFootprint:
    root = Path(model_path)
    config_path = root / "config.json"
    if not config_path.is_file():
        raise ValueError(f"cannot read {config_path}: a model directory needs config.json")
    config = json.loads(config_path.read_text())
    text = config.get("text_config") or config

    layers = int(text["num_hidden_layers"])
    kv_heads = int(text["num_key_value_heads"])
    head_dim = int(
        text.get("head_dim") or int(text["hidden_size"]) // int(text["num_attention_heads"])
    )
    max_position = int(text["max_position_embeddings"])

    quantization = None
    quant = config.get("quantization_config") or {}
    if isinstance(quant, dict) and quant.get("quant_method"):
        quantization = str(quant["quant_method"])

    weight_bytes, source = _weight_bytes(root, config)

    return ModelFootprint(
        weight_bytes=weight_bytes,
        layers=layers,
        kv_heads=kv_heads,
        head_dim=head_dim,
        max_position=max_position,
        quantization=quantization,
        kv_bytes_per_token=2 * layers * kv_heads * head_dim * 2,
        source=source,
    )


def _weight_bytes(root: Path, config: Mapping[str, Any]) -> tuple[int, str]:
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text())
        total = (index.get("metadata") or {}).get("total_size")
        if total:
            return int(total), "index"
    shard_bytes = 0
    seen = False
    for pattern in ("*.safetensors", "*.bin"):
        for path in root.glob(pattern):
            seen = True
            shard_bytes += path.stat().st_size
    if seen:
        return shard_bytes, "files"
    params = config.get("num_parameters") or (config.get("text_config") or {}).get("num_parameters")
    if params:
        text = config.get("text_config") or config
        dtype = str(text.get("dtype") or text.get("torch_dtype") or "bfloat16")
        return int(params) * _DTYPE_BYTES.get(dtype, 2), "estimated"
    raise ValueError(
        f"cannot determine model weight size under {root}: no"
        " model.safetensors.index.json, no shard files, and config.json declares"
        " no num_parameters"
    )


def _seq_cap(sm_count: int) -> int:
    if sm_count >= 100:
        return 512
    if sm_count >= 64:
        return 128
    return 64


def _batched_tier(total_gb: float) -> int:
    for floor_gb, tokens in _BATCHED_TIERS:
        if total_gb >= floor_gb:
            return tokens
    return _BATCHED_SMALL


def _fp8_supported(device: Any) -> bool:
    return tuple(device.capability) >= _FP8_MIN_CAPABILITY


def _cell_width(sm_count: int, available_seqs: int) -> int:
    # Two cells keep the CPU side (scoring, protocol, checkpoint) busy while
    # the other waits on the serve. Below ~64 SMs the serve is the bottleneck
    # anyway, so a second cell only adds KV pressure; with one KV slot there
    # is nothing to overlap.
    if available_seqs < 2:
        return 1
    return 2 if sm_count >= 64 else 1


def size_serving(
    *,
    device: Any,
    footprint: ModelFootprint,
    prompt_upper_bound: int,
    declared: Mapping[str, Any],
) -> ServingProfile:
    sources: dict[str, str] = {}
    notes: list[str] = []

    total_bytes = float(device.total_memory_gb) * GIB
    free_bytes = float(device.free_memory_gb) * GIB

    util = declared.get("gpu_memory_utilization")
    if util is not None:
        util = float(util)
        sources["gpu_memory_utilization"] = "declared"
    else:
        util = _DEFAULT_UTILIZATION
        if free_bytes < total_bytes and free_bytes / total_bytes < util:
            util = free_bytes / total_bytes
            notes.append(
                f"gpu_memory_utilization shrunk to {util:.2f}: only"
                f" {device.free_memory_gb:.1f} of {device.total_memory_gb:.1f} GiB free"
            )
        sources["gpu_memory_utilization"] = "derived"

    tp_size = int(declared.get("tp_size") or 1)
    sources["tp_size"] = "declared" if declared.get("tp_size") else "derived"

    reserve = max(_RESERVE_MIN_BYTES, _RESERVE_FRACTION * total_bytes)
    budget = util * total_bytes - reserve
    per_card_weights = footprint.weight_bytes / tp_size
    pool = budget - per_card_weights
    if pool <= 0:
        needed_tp = int(footprint.weight_bytes // max(budget, 1)) + 1
        weight_gib = footprint.weight_bytes / GIB
        budget_gib = max(budget, 0) / GIB
        raise SizingConflict(
            f"model weights need {weight_gib:.1f} GiB but only {budget_gib:.1f} GiB"
            f" is usable on {device.name} ({device.total_memory_gb:.1f} GiB);"
            " use a quantized checkpoint or declare"
            f" tp_size={max(needed_tp, 2)}"
        )
    kv_pool_bytes = int(pool)
    kv16 = footprint.kv_bytes_per_token

    declared_len = declared.get("max_model_len")
    if declared_len is not None:
        declared_len = int(declared_len)
        sources["max_model_len"] = "declared"
        held = min(footprint.max_position, kv_pool_bytes // kv16)
        if declared_len > held:
            raise SizingConflict(
                f"declared max_model_len={declared_len} cannot be served on"
                f" {device.name}: at most {held} tokens fit one sequence at"
                f" fp16 KV in a {kv_pool_bytes} byte pool",
                available=held,
            )
        length = declared_len
    else:
        sources["max_model_len"] = "derived"
        length = min(footprint.max_position, max(prompt_upper_bound, 1))
        # One request must fit without relying on fp8 KV; shrink the window if
        # it does not (fp8 would fit more, but the fp16 floor is the guarantee).
        fit16 = kv_pool_bytes // (length * kv16)
        if fit16 < 1:
            length = kv_pool_bytes // kv16
            if length < 1:
                raise SizingConflict(
                    f"KV cache pool of {kv_pool_bytes} bytes on {device.name}"
                    " cannot hold a single token: lower gpu_memory_utilization"
                    " further, use a quantized checkpoint, or add a GPU"
                )

    declared_kv = declared.get("kv_cache_dtype")
    if declared_kv is not None and str(declared_kv) != "auto":
        kv_dtype = str(declared_kv)
        sources["kv_cache_dtype"] = "declared"
        if kv_dtype == "fp8" and not _fp8_supported(device):
            major, minor = device.capability
            raise SizingConflict(
                f"declared kv_cache_dtype=fp8 requires compute capability >="
                f" 8.9 but {device.name} reports {major}.{minor}"
            )
    else:
        fit16 = kv_pool_bytes // (length * kv16)
        tight = fit16 < max(2, _seq_cap(device.sm_count) // 2)
        if tight and _fp8_supported(device):
            kv_dtype = "fp8"
            notes.append(
                f"fp8 KV enabled: {fit16} fp16 sequences at {length} tokens is"
                " below the target width"
            )
        else:
            # Leave the dtype to the model: vLLM's flash-attn path needs the
            # KV cache to match the query/key dtype, so pinning fp16 breaks
            # every bf16 checkpoint at engine startup.
            kv_dtype = "auto"
            if tight:
                major, minor = device.capability
                notes.append(
                    f"fp8 KV skipped on {device.name} (compute capability"
                    f" {major}.{minor} < 8.9): keeping the model's KV dtype"
                )
        sources["kv_cache_dtype"] = "derived"

    per_token = kv16 // 2 if kv_dtype == "fp8" else kv16
    available_seqs = max(1, kv_pool_bytes // (length * per_token))

    declared_seqs = declared.get("max_num_seqs")
    if declared_seqs is not None:
        declared_seqs = int(declared_seqs)
        sources["max_num_seqs"] = "declared"
        if declared_seqs > available_seqs:
            raise SizingConflict(
                f"declared max_num_seqs={declared_seqs} exceeds the KV budget on"
                f" {device.name}: at most max_num_seqs={available_seqs} fit at"
                f" max_model_len={length} with {kv_dtype} KV",
                available=available_seqs,
            )
        max_num_seqs = declared_seqs
    else:
        sources["max_num_seqs"] = "derived"
        max_num_seqs = min(available_seqs, _seq_cap(device.sm_count))

    cell_parallel = max(1, min(_cell_width(device.sm_count, available_seqs), max_num_seqs))
    sources["cell_parallel"] = "derived"

    declared_batched = declared.get("max_num_batched_tokens")
    if declared_batched is not None:
        max_num_batched_tokens = int(declared_batched)
        sources["max_num_batched_tokens"] = "declared"
    else:
        max_num_batched_tokens = _batched_tier(device.total_memory_gb)
        sources["max_num_batched_tokens"] = "derived"

    declared_inflight = declared.get("max_inflight")
    if declared_inflight is not None:
        # Client-side concurrency: requests beyond max_num_seqs simply queue on
        # the server, so a larger value is legitimate and never rewritten.
        max_inflight = int(declared_inflight)
        sources["max_inflight"] = "declared"
    else:
        max_inflight = max_num_seqs
        sources["max_inflight"] = "derived"

    return ServingProfile(
        gpu_memory_utilization=util,
        max_model_len=length,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        tp_size=tp_size,
        kv_cache_dtype=kv_dtype,
        max_inflight=max_inflight,
        cell_parallel=cell_parallel,
        sources=sources,
        kv_pool_bytes=kv_pool_bytes,
        notes=tuple(notes),
    )
