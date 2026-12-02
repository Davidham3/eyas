from __future__ import annotations

import pytest

from eyas.backends.probe import DeviceInfo, probe_devices

GIB = 1024**3


class _Mem:
    def __init__(self, total: int, free: int) -> None:
        self.total = total
        self.free = free


class FakeNvml:
    NVML_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16

    def __init__(self, cards: list[dict], *, fail_init: bool = False) -> None:
        self.cards = cards
        self.fail_init = fail_init
        self.shutdown = False

    def nvmlInit(self) -> None:
        if self.fail_init:
            raise RuntimeError("NVML: Driver/library version mismatch")

    def nvmlShutdown(self) -> None:
        self.shutdown = True

    def nvmlDeviceGetCount(self) -> int:
        return len(self.cards)

    def nvmlDeviceGetHandleByIndex(self, i: int) -> int:
        return i

    def nvmlDeviceGetName(self, handle: int) -> bytes:
        return self.cards[handle]["name"].encode()

    def nvmlDeviceGetUUID(self, handle: int) -> bytes:
        return self.cards[handle].get("uuid", f"GPU-{handle}").encode()

    def nvmlDeviceGetMemoryInfo(self, handle: int) -> _Mem:
        return _Mem(self.cards[handle]["total"], self.cards[handle]["free"])

    def nvmlDeviceGetAttribute(self, handle: int, attr: int) -> int:
        assert attr == self.NVML_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
        return self.cards[handle]["sm"]

    def nvmlDeviceGetCudaComputeCapability(self, handle: int) -> tuple[int, int]:
        return self.cards[handle]["cap"]


class _Props:
    def __init__(self, name: str, total: int, sm: int, cap: tuple[int, int]) -> None:
        self.name = name
        self.total_memory = total
        self.multi_processor_count = sm
        self.major, self.minor = cap


class _Cuda:
    def __init__(self, cards: list[_Props]) -> None:
        self.cards = cards

    def device_count(self) -> int:
        return len(self.cards)

    def get_device_properties(self, i: int) -> _Props:
        return self.cards[i]

    def mem_get_info(self, i: int) -> tuple[int, int]:
        return (5 * GIB, self.cards[i].total_memory)


class FakeTorch:
    def __init__(self, cards: list[_Props]) -> None:
        self.cuda = _Cuda(cards)


def _l20(uuid: str = "GPU-a") -> dict:
    return {
        "name": "NVIDIA L20",
        "total": 48 * GIB,
        "free": 48 * GIB,
        "sm": 92,
        "cap": (8, 9),
        "uuid": uuid,
    }


def _a100() -> dict:
    return {
        "name": "NVIDIA A100-SXM4-80GB",
        "total": 80 * GIB,
        "free": 80 * GIB,
        "sm": 108,
        "cap": (8, 0),
    }


def test_probe_reads_cards_through_nvml() -> None:
    nvml = FakeNvml([_a100(), _l20()])
    devices = probe_devices(nvml=nvml)
    assert [d.index for d in devices] == [0, 1]
    assert devices[0] == DeviceInfo(0, "NVIDIA A100-SXM4-80GB", 80.0, 80.0, 108, (8, 0))
    assert devices[1].capability == (8, 9)
    assert nvml.shutdown is True


def test_probe_filters_by_visible_index() -> None:
    devices = probe_devices("1", nvml=FakeNvml([_a100(), _l20()]))
    assert [d.index for d in devices] == [1]


def test_probe_filters_by_visible_uuid() -> None:
    devices = probe_devices("GPU-b", nvml=FakeNvml([_a100(), _l20("GPU-b")]))
    assert [d.index for d in devices] == [1]


def test_probe_clamps_free_above_total() -> None:
    card = _a100()
    card["free"] = 100 * GIB
    devices = probe_devices(nvml=FakeNvml([card]))
    assert devices[0].free_memory_gb == 80.0


def test_probe_falls_back_to_torch() -> None:
    torch = FakeTorch([_Props("NVIDIA L20", 48 * GIB, 92, (8, 9))])
    devices = probe_devices(nvml=FakeNvml([], fail_init=True), torch_mod=torch)
    assert devices == [DeviceInfo(0, "NVIDIA L20", 48.0, 5.0, 92, (8, 9))]


def test_probe_fails_loudly_when_nothing_works() -> None:
    class NoCuda:
        cuda = None

    with pytest.raises(RuntimeError, match="declare"):
        probe_devices(nvml=FakeNvml([], fail_init=True), torch_mod=NoCuda())
