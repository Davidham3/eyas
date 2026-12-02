"""Device probing for preflight serving sizing (no CUDA context required).

The ordering mirrors the design's degradation ladder: NVML first (never
initializes a CUDA context), then torch's CUDA runtime, then a loud failure
that tells the operator which explicit parameters to declare instead. The
``nvml`` / ``torch_mod`` parameters are injection seams so the whole probe is
testable on a GPU-less host.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["DeviceInfo", "probe_devices"]

GIB = 1024**3


@dataclass(frozen=True)
class DeviceInfo:
    index: int
    name: str
    total_memory_gb: float
    free_memory_gb: float
    sm_count: int
    capability: tuple[int, int]


def probe_devices(
    visible: str | None = None,
    *,
    nvml: Any | None = None,
    torch_mod: Any | None = None,
) -> list[DeviceInfo]:
    """Enumerate the devices named by a ``CUDA_VISIBLE_DEVICES``-style string.

    ``visible=None`` means every device; ``""`` means none. Entries are card
    indices or UUIDs, exactly like the environment variable. Indices in the
    result are physical NVML indices, not positions in the filtered list.
    """
    if nvml is None:
        try:
            import pynvml as nvml  # type: ignore[no-redef]
        except Exception:
            nvml = None
    if nvml is not None:
        try:
            devices = _probe_nvml(nvml, visible)
            if devices or (visible or "").strip() == "":
                return devices
        except Exception:
            pass
    if torch_mod is None:
        try:
            import torch as torch_mod  # type: ignore[no-redef]
        except Exception:
            torch_mod = None
    if torch_mod is not None and getattr(torch_mod, "cuda", None) is not None:
        try:
            return _probe_torch(torch_mod, visible)
        except Exception:
            pass
    raise RuntimeError(
        "cannot probe GPU devices (NVML and torch.cuda both failed or reported no"
        " devices): declare gpu_memory_utilization and serve_args explicitly, or"
        " run on a host where nvidia-smi works"
    )


def _parse_visible(visible: str | None) -> tuple[set[int], set[str]] | None:
    if visible is None:
        return None
    indices: set[int] = set()
    uuids: set[str] = set()
    for raw in visible.split(","):
        entry = raw.strip()
        if not entry:
            continue
        if entry.isdigit():
            indices.add(int(entry))
        else:
            uuids.add(entry)
    return indices, uuids


def _selected(index: int, uuid: str, wanted: tuple[set[int], set[str]] | None) -> bool:
    if wanted is None:
        return True
    indices, uuids = wanted
    return index in indices or uuid in uuids


def _as_text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    return str(value)


def _probe_nvml(nvml: Any, visible: str | None) -> list[DeviceInfo]:
    wanted = _parse_visible(visible)
    nvml.nvmlInit()
    try:
        count = int(nvml.nvmlDeviceGetCount())
        devices: list[DeviceInfo] = []
        for index in range(count):
            handle = nvml.nvmlDeviceGetHandleByIndex(index)
            uuid = _as_text(nvml.nvmlDeviceGetUUID(handle))
            if not _selected(index, uuid, wanted):
                continue
            memory = nvml.nvmlDeviceGetMemoryInfo(handle)
            total = int(memory.total)
            free = min(int(memory.free), total)
            sm_count = int(
                nvml.nvmlDeviceGetAttribute(handle, nvml.NVML_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
            )
            major, minor = nvml.nvmlDeviceGetCudaComputeCapability(handle)
            devices.append(
                DeviceInfo(
                    index=index,
                    name=_as_text(nvml.nvmlDeviceGetName(handle)),
                    total_memory_gb=total / GIB,
                    free_memory_gb=free / GIB,
                    sm_count=sm_count,
                    capability=(int(major), int(minor)),
                )
            )
        return devices
    finally:
        try:
            nvml.nvmlShutdown()
        except Exception:
            pass


def _probe_torch(torch_mod: Any, visible: str | None) -> list[DeviceInfo]:
    wanted = _parse_visible(visible)
    cuda = torch_mod.cuda
    devices: list[DeviceInfo] = []
    for index in range(int(cuda.device_count())):
        if not _selected(index, str(index), wanted):
            continue
        props = cuda.get_device_properties(index)
        total = int(props.total_memory)
        free = total
        mem_get_info = getattr(cuda, "mem_get_info", None)
        if callable(mem_get_info):
            try:
                free = min(int(mem_get_info(index)[0]), total)
            except Exception:
                free = total
        devices.append(
            DeviceInfo(
                index=index,
                name=str(props.name),
                total_memory_gb=total / GIB,
                free_memory_gb=free / GIB,
                sm_count=int(props.multi_processor_count),
                capability=(int(props.major), int(props.minor)),
            )
        )
    return devices
