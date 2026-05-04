import ctypes
import ctypes.util
import re
import subprocess
from functools import lru_cache
from typing import Dict, List, Optional, Sequence


_MAP_ENTRY_RE = re.compile(r"PYE\|map\|([^|]+)\|([0-9a-fA-F]+)\|([0-9a-fA-F]+)")
_MAP_TRUNC_RE = re.compile(r"PYE\|maptrunc\|([^|]+)\|(\d+)")


def _sample_guard_expr(scope: str) -> str:
    if scope == "per_block":
        return "tx != 0 || ty != 0 || tz != 0"
    if scope == "per_grid":
        return "bx != 0 || by != 0 || bz != 0"
    return "bx != 0 || by != 0 || bz != 0 || tx != 0 || ty != 0 || tz != 0"


def _parse_map_entries(log_text: str) -> Dict[str, List[tuple[bytes, bytes]]]:
    parsed: Dict[str, List[tuple[bytes, bytes]]] = {}
    for map_name, key_hex, value_hex in _MAP_ENTRY_RE.findall(log_text):
        try:
            key = bytes.fromhex(key_hex)
            value = bytes.fromhex(value_hex)
        except ValueError:
            continue
        parsed.setdefault(map_name, []).append((key, value))
    return parsed


def _parse_map_truncations(log_text: str) -> Dict[str, int]:
    truncated: Dict[str, int] = {}
    for map_name, emitted in _MAP_TRUNC_RE.findall(log_text):
        try:
            truncated[map_name] = max(truncated.get(map_name, 0), int(emitted))
        except ValueError:
            continue
    return truncated


def _u16_le(raw: bytes) -> int:
    return int.from_bytes(raw[:2].ljust(2, b"\x00"), "little")


def _u32_le(raw: bytes) -> int:
    return int.from_bytes(raw[:4].ljust(4, b"\x00"), "little")


def _u64_le(raw: bytes) -> int:
    return int.from_bytes(raw[:8].ljust(8, b"\x00"), "little")


@lru_cache(maxsize=4096)
def _demangle_symbol(symbol: str) -> str:
    if not symbol:
        return symbol
    try:
        proc = subprocess.run(
            ["c++filt", symbol],
            text=True,
            capture_output=True,
            check=False,
        )
    except FileNotFoundError:
        return symbol
    if proc.returncode != 0:
        return symbol
    demangled = proc.stdout.strip()
    return demangled or symbol


def _short_kernel_name(symbol: str) -> str:
    demangled = _demangle_symbol(symbol)
    if "(" in demangled:
        return demangled.split("(", 1)[0].strip()
    return demangled.strip()


def _kernel_name(kernel_names: Optional[Sequence[str]], idx: int) -> str:
    if kernel_names and 0 <= idx < len(kernel_names):
        return _short_kernel_name(kernel_names[idx])
    return f"kernel_{idx}"


def _verbose_kv(**fields: object) -> str:
    parts: List[str] = []
    for key, value in fields.items():
        if isinstance(value, bool):
            value = "true" if value else "false"
        parts.append(f"{key}={value}")
    return ",".join(parts)


def _max_warps_per_sm_from_compute_cap(compute_capability: str) -> int:
    try:
        major_text, minor_text = compute_capability.split(".", 1)
        major = int(major_text.strip())
        minor = int(minor_text.strip())
    except Exception:
        return 64

    if major <= 1:
        return 24
    if major == 8 and minor in {6, 7, 9}:
        # GA10x/Ada class GPUs have 1536 max resident threads per SM (=48 warps).
        return 48
    return 64


def _query_cuda_multiprocessor_count() -> Optional[int]:
    candidates: List[str] = []
    found = ctypes.util.find_library("cudart")
    if found:
        candidates.append(found)
    candidates.extend(["libcudart.so", "libcudart.so.12", "libcudart.so.11.0"])

    cudart = None
    for name in candidates:
        try:
            cudart = ctypes.CDLL(name)
            break
        except Exception:
            continue
    if cudart is None:
        return None

    try:
        cuda_get_device = cudart.cudaGetDevice
        cuda_get_device.argtypes = [ctypes.POINTER(ctypes.c_int)]
        cuda_get_device.restype = ctypes.c_int

        cuda_set_device = cudart.cudaSetDevice
        cuda_set_device.argtypes = [ctypes.c_int]
        cuda_set_device.restype = ctypes.c_int

        cuda_device_get_attr = cudart.cudaDeviceGetAttribute
        cuda_device_get_attr.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        cuda_device_get_attr.restype = ctypes.c_int
    except Exception:
        return None

    # cudaDeviceAttr enum value for cudaDevAttrMultiProcessorCount
    cuda_dev_attr_multi_processor_count = 16

    device = ctypes.c_int(0)
    rc = cuda_get_device(ctypes.byref(device))
    if rc != 0:
        if cuda_set_device(0) != 0:
            return None
        if cuda_get_device(ctypes.byref(device)) != 0:
            return None

    sm_count = ctypes.c_int(0)
    rc = cuda_device_get_attr(
        ctypes.byref(sm_count),
        cuda_dev_attr_multi_processor_count,
        int(device.value),
    )
    if rc != 0 or sm_count.value <= 0:
        return None
    return int(sm_count.value)


def _query_cuda_driver_multiprocessor_count() -> Optional[int]:
    cuda = None
    for name in ["libcuda.so.1", "libcuda.so"]:
        try:
            cuda = ctypes.CDLL(name)
            break
        except Exception:
            continue
    if cuda is None:
        return None

    try:
        cu_init = cuda.cuInit
        cu_init.argtypes = [ctypes.c_uint]
        cu_init.restype = ctypes.c_int

        cu_device_get = cuda.cuDeviceGet
        cu_device_get.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        cu_device_get.restype = ctypes.c_int

        cu_device_get_attr = cuda.cuDeviceGetAttribute
        cu_device_get_attr.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        cu_device_get_attr.restype = ctypes.c_int
    except Exception:
        return None

    if cu_init(0) != 0:
        return None

    device = ctypes.c_int(0)
    if cu_device_get(ctypes.byref(device), 0) != 0:
        return None

    # CUdevice_attribute enum value for CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
    cu_device_attr_multi_processor_count = 16
    sm_count = ctypes.c_int(0)
    if (
        cu_device_get_attr(
            ctypes.byref(sm_count),
            cu_device_attr_multi_processor_count,
            int(device.value),
        )
        != 0
    ):
        return None

    if sm_count.value <= 0:
        return None
    return int(sm_count.value)


@lru_cache(maxsize=1)
def _query_gpu_sm_occupancy_spec() -> Dict[str, object]:
    spec: Dict[str, object] = {
        "gpu_name": "unknown",
        "compute_capability": "unknown",
        "theoretical_max_warps_per_sm": 64,
        "spec_source": "fallback_assumption",
        "total_sms": None,
        "sm_count_source": "unknown",
    }
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            capture_output=True,
            check=False,
        )
    except FileNotFoundError:
        return spec

    if proc.returncode != 0:
        return spec

    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        return spec

    first = lines[0]
    parts = [part.strip() for part in first.split(",", 1)]
    if not parts:
        return spec

    gpu_name = parts[0] if parts[0] else "unknown"
    compute_capability = parts[1] if len(parts) > 1 and parts[1] else "unknown"
    max_warps = _max_warps_per_sm_from_compute_cap(compute_capability)

    spec["gpu_name"] = gpu_name
    spec["compute_capability"] = compute_capability
    spec["theoretical_max_warps_per_sm"] = max_warps
    spec["spec_source"] = "nvidia_smi"

    sm_count = _query_cuda_multiprocessor_count()
    if sm_count is None:
        sm_count = _query_cuda_driver_multiprocessor_count()
    if sm_count is not None and sm_count > 0:
        spec["total_sms"] = int(sm_count)
        spec["sm_count_source"] = "cuda_runtime_or_driver"

    return spec
