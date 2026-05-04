import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence


@dataclass
class KernelSymbol:
    mangled: str
    demangled: str


def _run(cmd: Sequence[str]) -> str:
    out = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return out.stdout


def demangle_name(name: str) -> str:
    if not name.startswith("_Z"):
        return name
    try:
        return _run(["c++filt", name]).strip() or name
    except Exception:
        return name


def discover_kernels(binary: str) -> List[KernelSymbol]:
    path = Path(binary)
    if not path.exists():
        raise FileNotFoundError(f"binary not found: {binary}")

    symbols: List[str] = []
    try:
        text = _run(["cuobjdump", "-symbols", str(path)])
        symbols.extend(re.findall(r"\b_Z[A-Za-z0-9_]+\b", text))
    except Exception:
        pass

    if not symbols:
        try:
            text = _run(["cuobjdump", "-ptx", str(path)])
            symbols.extend(re.findall(r"\.entry\s+([^\s(]+)", text))
        except Exception:
            pass

    unique: Dict[str, KernelSymbol] = {}
    for mangled in symbols:
        if mangled in unique:
            continue
        unique[mangled] = KernelSymbol(mangled=mangled, demangled=demangle_name(mangled))

    return list(unique.values())


def detect_cuda_linkage_issue(binary: str) -> Optional[str]:
    path = Path(binary)
    if not path.exists():
        raise FileNotFoundError(f"binary not found: {binary}")

    required = [
        "cudaLaunchKernel",
        "__cudaRegisterFatBinary",
        "__cudaRegisterFatBinaryEnd",
    ]

    try:
        dynamic_symbols = _run(["nm", "-D", str(path)])
    except Exception:
        return None

    if all(sym in dynamic_symbols for sym in required):
        return None

    try:
        all_symbols = _run(["nm", str(path)])
    except Exception:
        return (
            "target does not expose expected dynamic CUDA runtime symbols "
            "(cudaLaunchKernel/__cudaRegisterFatBinary). Rebuild with shared "
            "cudart (e.g. nvcc -cudart shared)."
        )

    if any(sym in all_symbols for sym in required):
        return (
            "target appears to statically link CUDA runtime (cudart). "
            "bpftime CUDA attach cannot interpose static "
            "__cudaRegisterFatBinary/cudaLaunchKernel symbols. "
            "Rebuild with shared cudart (e.g. nvcc -cudart shared)."
        )

    return (
        "target is missing expected CUDA runtime hook symbols "
        "(cudaLaunchKernel/__cudaRegisterFatBinary). "
        "Rebuild with shared cudart (e.g. nvcc -cudart shared)."
    )


def select_kernels(all_kernels: List[KernelSymbol], requested: Sequence[str]) -> List[KernelSymbol]:
    if not requested:
        return all_kernels

    selected: List[KernelSymbol] = []
    seen = set()

    for req in requested:
        req_norm = req.strip()
        for item in all_kernels:
            if item.mangled == req_norm or item.demangled == req_norm or req_norm in item.demangled:
                if item.mangled not in seen:
                    selected.append(item)
                    seen.add(item.mangled)

    return selected
