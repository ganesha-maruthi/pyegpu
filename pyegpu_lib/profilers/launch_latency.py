import re
import statistics
from typing import Dict, List, Optional, Sequence

from .base import Profiler, ProfilerInfo, ProfilerOutputKind
from .common import _short_kernel_name, _verbose_kv


class LaunchLatencyProfiler(Profiler):
    info = ProfilerInfo(
        name="launch_latency",
        description="CPU launch to GPU kernel-start latency",
        manual_mode_safe=False,
    )

    def emit_bpf_sections(self, kernels: List[str]) -> str:
        sections: List[str] = [
            """
struct {
    __uint(type, BPF_MAP_TYPE_GPU_KERNEL_SHARED_ARRAY_MAP);
    __uint(max_entries, 1);
    __type(key, u32);
    __type(value, u64);
    __uint(map_flags, BPF_F_MMAPABLE);
} pye_launch_uprobe_ts SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_GPU_KERNEL_SHARED_ARRAY_MAP);
    __uint(max_entries, 1);
    __type(key, u32);
    __type(value, s64);
    __uint(map_flags, BPF_F_MMAPABLE);
} pye_launch_clock_offset SEC(".maps");

SEC("uprobe")
int BPF_KPROBE(launch_latency_uprobe, const void *func, u64 gridDim, u64 blockDim)
{
    u32 key = 0;
    u64 ts_calibrated = bpf_ktime_get_ns();
    bpf_map_update_elem(&pye_launch_uprobe_ts, &key, &ts_calibrated, BPF_ANY);
    return 0;
}
"""
        ]

        for idx, kernel in enumerate(kernels):
            sections.append(
                f"""
SEC("kprobe/{kernel}")
int cuda__launch_latency_enter_{idx}(void)
{{
    u64 bx = 0, by = 0, bz = 0;
    u64 tx = 0, ty = 0, tz = 0;
    bpf_get_block_idx(&bx, &by, &bz);
    bpf_get_thread_idx(&tx, &ty, &tz);
    if (bx != 0 || by != 0 || bz != 0 || tx != 0 || ty != 0 || tz != 0)
        return 0;

    u32 key = 0;
    u64 *cpu_ts = bpf_map_lookup_elem(&pye_launch_uprobe_ts, &key);
    if (!cpu_ts)
        return 0;

    if (*cpu_ts == 0)
        return 0;

    u64 gpu_ts = bpf_get_globaltimer();
    if (gpu_ts > *cpu_ts) {{
        u64 delta = gpu_ts - *cpu_ts;
        bpf_printk("PYE|launch_latency|{kernel}|%llu\\n", delta);
    }}
    return 0;
}}
"""
            )

        return "\n".join(sections)

    def output_kind(self) -> ProfilerOutputKind:
        return ProfilerOutputKind.STREAM_EVENTS

    def event_tag(self) -> Optional[str]:
        return "launch_latency"

    def parse_server_log(
        self,
        log_text: str,
        kernel_names: Optional[Sequence[str]] = None,
    ) -> Dict:
        del kernel_names
        samples_by_kernel_raw: Dict[str, List[int]] = {}
        launch_events: List[Dict[str, object]] = []
        for kernel, ns in re.findall(r"PYE\|launch_latency\|([^|]+)\|(\d+)", log_text):
            short_kernel = _short_kernel_name(kernel)
            latency_ns = int(ns)
            samples_by_kernel_raw.setdefault(short_kernel, []).append(latency_ns)
            launch_events.append(
                {
                    "kernel": short_kernel,
                    "raw_latency_ns": latency_ns,
                }
            )

        all_raw_values: List[int] = []
        for values in samples_by_kernel_raw.values():
            all_raw_values.extend(values)
        all_raw_values.sort()

        normalization_baseline_ns = 0
        normalized_samples = False
        if all_raw_values and all_raw_values[0] >= 1_000_000_000_000_000:
            normalized_samples = True
            normalization_baseline_ns = all_raw_values[0]

        def _adjust_latency(value: int) -> int:
            if not normalized_samples:
                return value
            adjusted = value - normalization_baseline_ns
            return adjusted if adjusted >= 0 else 0

        samples_by_kernel: Dict[str, List[int]] = {
            kernel: [_adjust_latency(v) for v in values]
            for kernel, values in samples_by_kernel_raw.items()
        }

        for launch in launch_events:
            raw_ns = int(launch.get("raw_latency_ns", 0))
            adj_ns = _adjust_latency(raw_ns)
            launch["latency_ns"] = adj_ns
            launch["latency_us"] = round(adj_ns / 1000.0, 3)
            if not normalized_samples:
                launch.pop("raw_latency_ns", None)

        all_values: List[int] = []
        for values in samples_by_kernel.values():
            all_values.extend(values)
        all_values.sort()

        def _percentile(sorted_vals: List[int], q: float) -> int:
            if not sorted_vals:
                return 0
            if len(sorted_vals) == 1:
                return sorted_vals[0]
            pos = (len(sorted_vals) - 1) * q
            lo = int(pos)
            hi = min(lo + 1, len(sorted_vals) - 1)
            if lo == hi:
                return sorted_vals[lo]
            frac = pos - lo
            return int(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac)

        histogram_bins = [
            (1_000, "lt_1us"),
            (10_000, "1us_10us"),
            (100_000, "10us_100us"),
            (1_000_000, "100us_1ms"),
            (10_000_000, "1ms_10ms"),
            (100_000_000, "10ms_100ms"),
            (1_000_000_000, "100ms_1s"),
            (None, "ge_1s"),
        ]
        hist_counts = {label: 0 for _, label in histogram_bins}
        for value in all_values:
            for upper, label in histogram_bins:
                if upper is None or value < upper:
                    hist_counts[label] += 1
                    break

        kernels = []
        for kernel, vals in sorted(samples_by_kernel.items(), key=lambda kv: kv[0]):
            vals_sorted = sorted(vals)
            kernels.append(
                {
                    "kernel": kernel,
                    "count": len(vals_sorted),
                    "avg_ns": int(statistics.fmean(vals_sorted)),
                    "avg_us": round(statistics.fmean(vals_sorted) / 1000.0, 3),
                    "p95_ns": _percentile(vals_sorted, 0.95),
                    "p95_us": round(_percentile(vals_sorted, 0.95) / 1000.0, 3),
                    "min_ns": vals_sorted[0],
                    "max_ns": vals_sorted[-1],
                }
            )

        avg_ns = int(statistics.fmean(all_values)) if all_values else 0
        summary = {
            "total_samples": len(all_values),
            # "launch_hook_hits": len(launch_events),
            # "min_ns": all_values[0] if all_values else 0,
            "p50_ns": _percentile(all_values, 0.50),
            "p95_ns": _percentile(all_values, 0.95),
            "p99_ns": _percentile(all_values, 0.99),
            "max_ns": all_values[-1] if all_values else 0,
            "avg_ns": avg_ns,
            # "avg_us": round(avg_ns / 1000.0, 3),
            # "normalized_samples": normalized_samples,
            # "normalization_baseline_ns": normalization_baseline_ns,
            "bucket_lt_1us": hist_counts["lt_1us"],
            "bucket_1us_10us": hist_counts["1us_10us"],
            "bucket_10us_100us": hist_counts["10us_100us"],
            "bucket_100us_1ms": hist_counts["100us_1ms"],
            "bucket_1ms_10ms": hist_counts["1ms_10ms"],
            "bucket_10ms_100ms": hist_counts["10ms_100ms"],
            "bucket_100ms_1s": hist_counts["100ms_1s"],
            "bucket_ge_1s": hist_counts["ge_1s"],
        }
        if not all_values:
            summary["collection_warning"] = "no_matched_cpu_launch_timestamps"

        return {
            "summary": summary,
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
