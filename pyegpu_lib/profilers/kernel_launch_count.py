import re
from typing import Dict, List, Optional, Sequence

from .base import Profiler, ProfilerInfo
from .common import _kernel_name, _parse_map_entries, _sample_guard_expr, _u32_le, _u64_le, _verbose_kv


class KernelLaunchCountProfiler(Profiler):
    info = ProfilerInfo(
        name="kernel_launch_count",
        description="Count sampled kernel launches",
    )

    def emit_bpf_sections(self, kernels: List[str]) -> str:
        sample_guard = _sample_guard_expr(self.sampling_scope())
        sections: List[str] = [
            f"""
struct {{
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, {max(1, len(kernels))});
    __type(key, u32);
    __type(value, u64);
}} pye_launch_count SEC(".maps");
"""
        ]

        for idx, kernel in enumerate(kernels):
            sections.append(
                f"""
SEC("kretprobe/{kernel}")
int cuda__launch_count_{idx}(void)
{{
    u64 bx = 0, by = 0, bz = 0;
    u64 tx = 0, ty = 0, tz = 0;
    bpf_get_block_idx(&bx, &by, &bz);
    bpf_get_thread_idx(&tx, &ty, &tz);
    if ({sample_guard})
        return 0;

    u32 kidx_count = {idx};
    u64 *launch_cnt_ptr = bpf_map_lookup_elem(&pye_launch_count, &kidx_count);
    if (launch_cnt_ptr)
        __atomic_add_fetch(launch_cnt_ptr, 1, __ATOMIC_SEQ_CST);
    return 0;
}}
"""
            )

        return "\n".join(sections)

    def parse_server_log(
        self,
        log_text: str,
        kernel_names: Optional[Sequence[str]] = None,
    ) -> Dict:
        maps = _parse_map_entries(log_text)
        entries = maps.get("pye_launch_count", [])

        if entries:
            rows = []
            total = 0
            for key_raw, value_raw in entries:
                idx = _u32_le(key_raw)
                count = _u64_le(value_raw)
                if count <= 0:
                    continue
                rows.append({"kernel": _kernel_name(kernel_names, idx), "launches": count})
                total += count

            rows.sort(key=lambda row: row["kernel"])
            return {
                "summary": {
                    "total_launches": total,
                    "kernel_count": len(rows),
                },
                "kernels": rows,
            }

        by_kernel: Dict[str, int] = {}
        for kernel in re.findall(r"PYE\|count\|([^|\n]+)", log_text):
            by_kernel[kernel] = by_kernel.get(kernel, 0) + 1

        rows = [
            {"kernel": kernel, "launches": count}
            for kernel, count in sorted(by_kernel.items(), key=lambda kv: kv[0])
        ]
        total = sum(by_kernel.values())

        return {
            "summary": {
                "total_launches": total,
                "kernel_count": len(rows),
            },
            "kernels": rows,
        }

    def format_verbose_output(self, parsed_result: Dict) -> List[str]:
        lines: List[str] = []
        summary = parsed_result.get("summary", {})
        if isinstance(summary, dict):
            lines.append(_verbose_kv(profiler=self.name, record="summary", **summary))
        for row in parsed_result.get("kernels", []):
            if not isinstance(row, dict):
                continue
            lines.append(_verbose_kv(profiler=self.name, record="kernel", **row))
        return lines
