import re
from typing import Dict, List, Optional, Sequence

from .base import Profiler, ProfilerInfo, ProfilerOutputKind
from .common import _sample_guard_expr, _short_kernel_name, _verbose_kv


class KernelExitTraceProfiler(Profiler):
    info = ProfilerInfo(
        name="kernel_exit_trace",
        description="Capture per-thread exit timestamps",
    )

    def emit_bpf_sections(self, kernels: List[str]) -> str:
        sample_guard = _sample_guard_expr(self.sampling_scope())
        sections: List[str] = []
        for idx, kernel in enumerate(kernels):
            sections.append(
                f"""
SEC("kretprobe/{kernel}")
int cuda__exit_trace_{idx}(void)
{{
    u64 bx = 0, by = 0, bz = 0;
    u64 tx = 0, ty = 0, tz = 0;
    bpf_get_block_idx(&bx, &by, &bz);
    bpf_get_thread_idx(&tx, &ty, &tz);
    if ({sample_guard})
        return 0;
    u64 ts = bpf_get_globaltimer();
    bpf_printk("PYE|exit|{kernel}|%llu|%llu\\n", tx, ts);
    return 0;
}}
"""
            )
        return "\n".join(sections)

    def output_kind(self) -> ProfilerOutputKind:
        return ProfilerOutputKind.STREAM_EVENTS

    def event_tag(self) -> Optional[str]:
        return "exit"

    def parse_server_log(
        self,
        log_text: str,
        kernel_names: Optional[Sequence[str]] = None,
    ) -> Dict:
        del kernel_names
        events = []
        for kernel, x, ts in re.findall(
            r"PYE\|exit\|([^|]+)\|(\d+)\|(\d+)",
            log_text,
        ):
            events.append(
                {
                    "kernel": _short_kernel_name(kernel),
                    "thread": [int(x), 0, 0],
                    "timestamp_ns": int(ts),
                }
            )

        return {
            "summary": {
                "total_events": len(events),
            },
            "events_preview": events[:200],
        }

    def format_verbose_output(self, parsed_result: Dict) -> List[str]:
        lines: List[str] = []
        summary = parsed_result.get("summary", {})
        if isinstance(summary, dict):
            lines.append(_verbose_kv(profiler=self.name, record="summary", **summary))
        preview = parsed_result.get("events_preview", [])
        for event in preview[:80]:
            if not isinstance(event, dict):
                continue
            thread = event.get("thread", [0, 0, 0])
            tx = thread[0] if isinstance(thread, list) and len(thread) > 0 else 0
            ty = thread[1] if isinstance(thread, list) and len(thread) > 1 else 0
            tz = thread[2] if isinstance(thread, list) and len(thread) > 2 else 0
            lines.append(
                _verbose_kv(
                    profiler=self.name,
                    record="event",
                    kernel=event.get("kernel", "unknown"),
                    thread_x=tx,
                    thread_y=ty,
                    thread_z=tz,
                    timestamp_ns=event.get("timestamp_ns", 0),
                )
            )
        if len(preview) > 80:
            lines.append(_verbose_kv(profiler=self.name, record="truncated", shown=80, total=len(preview)))
        return lines
