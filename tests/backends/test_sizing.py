from __future__ import annotations

from pathlib import Path

import pytest

from eyas.backends.probe import DeviceInfo
from eyas.backends.sizing import ModelFootprint, SizingConflict, read_footprint, size_serving

GIB = 1024**3
FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "checkpoints"


def device(
    total_gb: float,
    *,
    free_gb: float | None = None,
    sm: int = 108,
    cap: tuple[int, int] = (8, 0),
    name: str = "A100-80G",
) -> DeviceInfo:
    return DeviceInfo(
        index=0,
        name=name,
        total_memory_gb=float(total_gb),
        free_memory_gb=float(total_gb if free_gb is None else free_gb),
        sm_count=sm,
        capability=cap,
    )


def fp2b(weight: int = 4_548_144_832) -> ModelFootprint:
    return ModelFootprint(weight, 24, 2, 256, 262144, None, 48 * 1024, "index")


def fp9b(weight: int = 19_306_216_416) -> ModelFootprint:
    return ModelFootprint(weight, 32, 4, 256, 262144, None, 128 * 1024, "index")


def fp27b(weight: int) -> ModelFootprint:
    return ModelFootprint(weight, 64, 4, 256, 262144, None, 256 * 1024, "index")


def test_kv_per_token_matches_kv_heads_math() -> None:
    assert fp2b().kv_bytes_per_token == 2 * 24 * 2 * 256 * 2
    assert fp9b().kv_bytes_per_token == 2 * 32 * 4 * 256 * 2


def test_8gb_card_derives_a_fitting_profile() -> None:
    fp = fp2b()
    p = size_serving(
        device=device(8, sm=34, cap=(8, 9), name="4060Ti-8G"),
        footprint=fp,
        prompt_upper_bound=8192,
        declared={},
    )
    assert p.max_num_seqs >= 1
    assert p.max_model_len <= 8192
    per = fp.kv_bytes_per_token // 2 if p.kv_cache_dtype == "fp8" else fp.kv_bytes_per_token
    assert p.max_num_seqs * p.max_model_len * per <= p.kv_pool_bytes
    assert p.kv_cache_dtype == "fp8"
    assert p.sources["max_num_seqs"] == "derived"


def test_48gb_card_refuses_to_inherit_the_full_context() -> None:
    p = size_serving(
        device=device(48, sm=92, cap=(8, 9), name="L20-48G"),
        footprint=fp9b(),
        prompt_upper_bound=8192,
        declared={},
    )
    assert p.max_model_len == 8192
    assert p.max_model_len < 262144
    assert p.max_num_seqs >= 1
    per = 128 * 1024 // 2
    assert p.max_num_seqs * p.max_model_len * per <= p.kv_pool_bytes
    assert p.kv_cache_dtype == "fp8"


def test_48gb_card_refuses_bf16_27b_with_numbers() -> None:
    with pytest.raises(SizingConflict) as exc:
        size_serving(
            device=device(48, sm=92, cap=(8, 9), name="L20-48G"),
            footprint=fp27b(52_000_000_000),
            prompt_upper_bound=8192,
            declared={},
        )
    msg = str(exc.value)
    assert "48.4 GiB" in msg
    assert "quantized" in msg
    assert "tp_size=2" in msg


def test_48gb_card_accepts_the_same_27b_as_int4() -> None:
    p = size_serving(
        device=device(48, sm=92, cap=(8, 9), name="L20-48G"),
        footprint=fp27b(13_000_000_000),
        prompt_upper_bound=8192,
        declared={},
    )
    assert p.max_num_seqs >= 1
    assert p.max_model_len == 8192


def test_tp_two_fits_bf16_27b_on_48gb_cards() -> None:
    p = size_serving(
        device=device(48, sm=92, cap=(8, 9), name="L20-48G"),
        footprint=fp27b(52_000_000_000),
        prompt_upper_bound=8192,
        declared={"tp_size": 2},
    )
    assert p.tp_size == 2
    assert p.sources["tp_size"] == "declared"
    assert p.max_num_seqs >= 1


def test_declared_sequences_conflict_reports_the_available_cap() -> None:
    with pytest.raises(SizingConflict) as exc:
        size_serving(
            device=device(48, sm=92, cap=(8, 9), name="L20-48G"),
            footprint=fp9b(),
            prompt_upper_bound=8192,
            declared={"max_num_seqs": 512},
        )
    assert exc.value.available == 42
    msg = str(exc.value)
    assert "max_num_seqs=512" in msg
    assert "42" in msg


def test_declared_model_len_conflict_reports_the_available_length() -> None:
    with pytest.raises(SizingConflict) as exc:
        size_serving(
            device=device(48, sm=92, cap=(8, 9), name="L20-48G"),
            footprint=fp9b(),
            prompt_upper_bound=8192,
            declared={"max_model_len": 262144},
        )
    msg = str(exc.value)
    assert "262144" in msg
    assert exc.value.available is not None and exc.value.available < 262144


def test_declared_values_always_win_and_are_marked() -> None:
    p = size_serving(
        device=device(80),
        footprint=fp2b(),
        prompt_upper_bound=8192,
        declared={
            "gpu_memory_utilization": 0.85,
            "max_num_seqs": 64,
            "max_num_batched_tokens": 4096,
            "max_inflight": 32,
        },
    )
    assert p.gpu_memory_utilization == 0.85
    assert p.max_num_seqs == 64
    assert p.max_num_batched_tokens == 4096
    assert p.max_inflight == 32
    for key in ("gpu_memory_utilization", "max_num_seqs", "max_num_batched_tokens", "max_inflight"):
        assert p.sources[key] == "declared"
    assert p.sources["max_model_len"] == "derived"
    assert p.kv_cache_dtype == "auto"


def test_slightly_busy_card_keeps_the_default_without_a_shrink_note() -> None:
    p = size_serving(
        device=device(48, free_gb=47.5, sm=92, cap=(8, 9), name="L20-48G"),
        footprint=fp9b(),
        prompt_upper_bound=8192,
        declared={},
    )
    assert p.gpu_memory_utilization == 0.9
    assert not any("shrunk" in note for note in p.notes)


def test_co_tenancy_shrinks_the_default_and_says_why() -> None:
    p = size_serving(
        device=device(48, free_gb=30, sm=92, cap=(8, 9), name="L20-48G"),
        footprint=fp9b(),
        prompt_upper_bound=8192,
        declared={},
    )
    assert p.gpu_memory_utilization == pytest.approx(30 / 48)
    assert any("shrunk" in note and "30.0" in note for note in p.notes)


def test_a100_defaults_leave_the_kv_dtype_to_the_model() -> None:
    p = size_serving(
        device=device(80),
        footprint=fp9b(),
        prompt_upper_bound=8192,
        declared={},
    )
    assert p.gpu_memory_utilization == 0.9
    assert p.max_num_batched_tokens == 32768
    # An explicit fp16 KV breaks flash-attn on bf16 checkpoints at startup.
    assert p.kv_cache_dtype == "auto"
    assert p.sources["gpu_memory_utilization"] == "derived"


def test_v100_skips_fp8_and_says_why() -> None:
    p = size_serving(
        device=device(32, sm=80, cap=(7, 0), name="V100-32G"),
        footprint=fp27b(13_000_000_000),
        prompt_upper_bound=8192,
        declared={},
    )
    assert p.kv_cache_dtype == "auto"
    assert any("fp8" in note and "skipped" in note for note in p.notes)


def test_declared_fp8_on_unsupported_card_fails_fast() -> None:
    with pytest.raises(SizingConflict) as exc:
        size_serving(
            device=device(32, sm=80, cap=(7, 0), name="V100-32G"),
            footprint=fp9b(),
            prompt_upper_bound=8192,
            declared={"kv_cache_dtype": "fp8"},
        )
    assert "fp8" in str(exc.value)


def test_huge_context_shrinks_to_what_one_sequence_can_hold() -> None:
    p = size_serving(
        device=device(48, sm=92, cap=(8, 9), name="L20-48G"),
        footprint=fp9b(),
        prompt_upper_bound=200_000,
        declared={},
    )
    assert 1 <= p.max_model_len < 200_000
    per = 128 * 1024 // 2 if p.kv_cache_dtype == "fp8" else 128 * 1024
    assert p.max_num_seqs == max(1, p.kv_pool_bytes // (p.max_model_len * per))


def test_batched_tier_follows_card_size() -> None:
    small = size_serving(
        device=device(8, sm=34, cap=(8, 9), name="4060Ti-8G"),
        footprint=fp2b(),
        prompt_upper_bound=8192,
        declared={},
    )
    mid = size_serving(
        device=device(48, sm=92, cap=(8, 9), name="L20-48G"),
        footprint=fp9b(),
        prompt_upper_bound=8192,
        declared={},
    )
    assert small.max_num_batched_tokens == 8192
    assert mid.max_num_batched_tokens == 16384


def test_cell_width_follows_the_card_class() -> None:
    big = size_serving(
        device=device(80),
        footprint=fp9b(),
        prompt_upper_bound=8192,
        declared={},
    )
    mid = size_serving(
        device=device(48, sm=92, cap=(8, 9), name="L20-48G"),
        footprint=fp9b(),
        prompt_upper_bound=8192,
        declared={},
    )
    small = size_serving(
        device=device(8, sm=34, cap=(8, 9), name="4060Ti-8G"),
        footprint=fp2b(),
        prompt_upper_bound=8192,
        declared={},
    )
    assert big.cell_parallel == 2
    assert mid.cell_parallel == 2
    assert small.cell_parallel == 1
    assert big.sources["cell_parallel"] == "derived"


def test_cell_width_never_exceeds_the_sequence_slots() -> None:
    p = size_serving(
        device=device(80),
        footprint=fp9b(),
        prompt_upper_bound=8192,
        declared={"max_num_seqs": 1},
    )
    assert p.max_num_seqs == 1
    assert p.cell_parallel == 1


def test_read_footprint_from_the_index() -> None:
    fp = read_footprint(FIXTURES / "q9b_bf16")
    assert fp.weight_bytes == 19_306_216_416
    assert fp.layers == 32
    assert fp.kv_heads == 4
    assert fp.head_dim == 256
    assert fp.max_position == 262144
    assert fp.kv_bytes_per_token == 128 * 1024
    assert fp.quantization is None
    assert fp.source == "index"


def test_read_footprint_reports_the_quantization_method() -> None:
    fp = read_footprint(FIXTURES / "q27b_int4")
    assert fp.quantization == "awq"
    assert fp.weight_bytes == 13_000_000_000


def test_read_footprint_without_an_index_estimates_from_parameters() -> None:
    fp = read_footprint(FIXTURES / "noindex")
    assert fp.source == "estimated"
    assert fp.weight_bytes == 4_000_000_000


def test_read_footprint_without_config_fails_loudly(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="config.json"):
        read_footprint(tmp_path)
