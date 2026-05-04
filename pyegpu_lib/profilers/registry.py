from typing import Dict, List, Optional

from .base import Profiler
from .kernel_exit_trace import KernelExitTraceProfiler
from .launch_latency import LaunchLatencyProfiler
from .kernel_launch_count import KernelLaunchCountProfiler
from .kernel_timing import KernelTimingProfiler
from .sm_occupancy import SmOccupancyProfiler


def build_registry(verbose_overrides: Optional[Dict[str, bool]] = None) -> Dict[str, Profiler]:
    overrides = verbose_overrides or {}
    profilers: List[Profiler] = [
        KernelTimingProfiler(verbose=overrides.get("kernel_timing", False)),
        KernelExitTraceProfiler(verbose=overrides.get("kernel_exit_trace", False)),
        LaunchLatencyProfiler(verbose=overrides.get("launch_latency", False)),
        KernelLaunchCountProfiler(verbose=overrides.get("kernel_launch_count", False)),
        SmOccupancyProfiler(verbose=overrides.get("sm_occupancy", False)),
    ]
    return {p.name: p for p in profilers}
