import re
import statistics
from typing import Dict, List, Optional, Sequence

from .base import Profiler, ProfilerInfo, ProfilerOutputKind
from .common import _sample_guard_expr, _short_kernel_name, _verbose_kv


class KernelTimingProfiler(Profiler):
    info = ProfilerInfo(
        name="kernel_timing",
        description="Measure per-kernel execution duration",
    )

    def emit_bpf_sections(self, kernels: List[str]) -> str:
        sample_guard = _sample_guard_expr(self.sampling_scope())
        sections = [
            """
struct {
    __uint(type, BPF_MAP_TYPE_HASH);
    __uint(max_entries, 65536);
    __type(key, u64);
    __type(value, u64);
} pye_timing_start SEC(".maps");
"""
        ]

        for idx, kernel in enumerate(kernels):
            sections.append(
                f"""
SEC("kprobe/{kernel}")
int cuda__timing_enter_{idx}(void)
{{
    u64 bx = 0, by = 0, bz = 0;
    u64 tx = 0, ty = 0, tz = 0;
    bpf_get_block_idx(&bx, &by, &bz);
    bpf_get_thread_idx(&tx, &ty, &tz);
    if ({sample_guard})
        return 0;
    u64 ts = bpf_get_globaltimer();
    u64 key = ((bx & 0xffffffffULL) << 32) | (tx & 0xffffffffULL);
    bpf_map_update_elem(&pye_timing_start, &key, &ts, BPF_ANY);
    return 0;
}}

SEC("kretprobe/{kernel}")
int cuda__timing_exit_{idx}(void)
{{
    u64 bx = 0, by = 0, bz = 0;
    u64 tx = 0, ty = 0, tz = 0;
    bpf_get_block_idx(&bx, &by, &bz);
    bpf_get_thread_idx(&tx, &ty, &tz);
    if ({sample_guard})
        return 0;
    u64 key = ((bx & 0xffffffffULL) << 32) | (tx & 0xffffffffULL);
    u64 *start = bpf_map_lookup_elem(&pye_timing_start, &key);
    if (start) {{
        u64 delta = bpf_get_globaltimer() - *start;
        bpf_map_delete_elem(&pye_timing_start, &key);
        bpf_printk("PYE|timing|{kernel}|%llu\\n", delta);
    }}
    return 0;
}}
"""
            )

        return "\n".join(sections)

    def output_kind(self) -> ProfilerOutputKind:
        return ProfilerOutputKind.STREAM_EVENTS

    def event_tag(self) -> Optional[str]:
        return "timing"

    def parse_server_log(
        self,
        log_text: str,
        kernel_names: Optional[Sequence[str]] = None,
    ) -> Dict:
        del kernel_names
        sample_by_kernel: Dict[str, List[int]] = {}
        launch_events: List[Dict[str, object]] = []
        for kernel, ns in re.findall(r"PYE\|timing\|([^|]+)\|(\d+)", log_text):
            short_kernel = _short_kernel_name(kernel)
            duration_ns = int(ns)
            sample_by_kernel.setdefault(short_kernel, []).append(duration_ns)
            launch_events.append(
                {
                    "kernel": short_kernel,
                    "duration_ns": duration_ns,
                }
            )

        kernels = []
        all_values: List[int] = []
        for kernel, vals in sample_by_kernel.items():
            all_values.extend(vals)
            kernels.append(
                {
                    "kernel": kernel,
                    "count": len(vals),
                    "min_ns": min(vals),
                    "max_ns": max(vals),
                    "avg_ns": int(statistics.fmean(vals)),
                }
            )

        return {
            "summary": {
                "total_samples": len(all_values),
                "global_min_ns": min(all_values) if all_values else 0,
                "global_max_ns": max(all_values) if all_values else 0,
                "global_avg_ns": int(statistics.fmean(all_values)) if all_values else 0,
            },
            "kernels": kernels,
            "launches": launch_events,
        }

    def format_verbose_output(self, parsed_result: Dict) -> List[str]:
        lines: List[str] = []
        summary = parsed_result.get("summary", {})
        if isinstance(summary, dict):
            lines.append(_verbose_kv(profiler=self.name, record="summary", **summary))
        for launch in parsed_result.get("launches", []):
            if not isinstance(launch, dict):
                continue
            lines.append(_verbose_kv(profiler=self.name, record="launch", **launch))
        for row in parsed_result.get("kernels", []):
            if not isinstance(row, dict):
                continue
            lines.append(_verbose_kv(profiler=self.name, record="kernel", **row))
        return lines
