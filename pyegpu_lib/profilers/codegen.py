from typing import List, Sequence, Set

from .base import Profiler


def _active_profilers(profilers: Sequence[Profiler]) -> List[Profiler]:
    suppressed: Set[str] = set()
    for profiler in profilers:
        suppressed.update(profiler.suppresses_profiler_names())
    return [profiler for profiler in profilers if profiler.name not in suppressed]


def _sample_guard_for(profilers: Sequence[Profiler]) -> str:
    if any(profiler.sampling_scope() == "per_block" for profiler in profilers):
        return "tx != 0 || ty != 0 || tz != 0"
    if any(profiler.sampling_scope() == "per_grid" for profiler in profilers):
        return "bx != 0 || by != 0 || bz != 0"
    return "bx != 0 || by != 0 || bz != 0 || tx != 0 || ty != 0 || tz != 0"


def render_combined_bpf_source(profilers: Sequence[Profiler], kernels: List[str]) -> str:
    active = _active_profilers(profilers)
    if len(active) <= 1:
        prologue = [
            "#define BPF_NO_GLOBAL_DATA",
            "#include <vmlinux.h>",
            "#include <bpf/bpf_helpers.h>",
            "#include <bpf/bpf_tracing.h>",
            "",
            "#define BPF_MAP_TYPE_GPU_KERNEL_SHARED_ARRAY_MAP 1504",
            "",
            "static const u64 (*bpf_get_globaltimer)(void) = (void *)502;",
            "static const u64 (*bpf_get_block_idx)(u64 *x, u64 *y, u64 *z) = (void *)503;",
            "static const u64 (*bpf_get_block_dim)(u64 *x, u64 *y, u64 *z) = (void *)504;",
            "static const u64 (*bpf_get_thread_idx)(u64 *x, u64 *y, u64 *z) = (void *)505;",
            "static const u64 (*bpf_get_grid_dim)(u64 *x, u64 *y, u64 *z) = (void *)508;",
            "static const u64 (*bpf_get_sm_id)(void) = (void *)509;",
            "static const u64 (*bpf_get_warp_id)(void) = (void *)510;",
            "static const u64 (*bpf_get_lane_id)(void) = (void *)511;",
            "",
        ]

        sections: List[str] = [profiler.emit_bpf_sections(kernels).strip() for profiler in active]
        sections = [s for s in sections if s]
        return "\n".join(prologue + sections + ["", "char LICENSE[] SEC(\"license\") = \"GPL\";"])

    sample_guard = _sample_guard_for(active)
    kernel_count = max(1, len(kernels))
    names = {profiler.name for profiler in active}

    want_timing = "kernel_timing" in names
    want_exit_trace = "kernel_exit_trace" in names
    want_launch_latency = "launch_latency" in names
    want_launch_count = "kernel_launch_count" in names

    prologue = [
        "#define BPF_NO_GLOBAL_DATA",
        "#include <vmlinux.h>",
        "#include <bpf/bpf_helpers.h>",
        "#include <bpf/bpf_tracing.h>",
        "",
        "#define BPF_MAP_TYPE_GPU_KERNEL_SHARED_ARRAY_MAP 1504",
        "",
        "static const u64 (*bpf_get_globaltimer)(void) = (void *)502;",
        "static const u64 (*bpf_get_block_idx)(u64 *x, u64 *y, u64 *z) = (void *)503;",
        "static const u64 (*bpf_get_block_dim)(u64 *x, u64 *y, u64 *z) = (void *)504;",
        "static const u64 (*bpf_get_thread_idx)(u64 *x, u64 *y, u64 *z) = (void *)505;",
        "static const u64 (*bpf_get_grid_dim)(u64 *x, u64 *y, u64 *z) = (void *)508;",
        "static const u64 (*bpf_get_sm_id)(void) = (void *)509;",
        "static const u64 (*bpf_get_warp_id)(void) = (void *)510;",
        "static const u64 (*bpf_get_lane_id)(void) = (void *)511;",
        "",
    ]

    if want_timing:
        prologue.extend(
            [
                "struct {",
                "    __uint(type, BPF_MAP_TYPE_HASH);",
                "    __uint(max_entries, 65536);",
                "    __type(key, u64);",
                "    __type(value, u64);",
                "} pye_timing_start SEC(\".maps\");",
                "",
            ]
        )
    if want_launch_latency:
        prologue.extend(
            [
                "struct {",
                "    __uint(type, BPF_MAP_TYPE_GPU_KERNEL_SHARED_ARRAY_MAP);",
                "    __uint(max_entries, 1);",
                "    __type(key, u32);",
                "    __type(value, u64);",
                "    __uint(map_flags, BPF_F_MMAPABLE);",
                "} pye_launch_uprobe_ts SEC(\".maps\");",
                "",
                "struct {",
                "    __uint(type, BPF_MAP_TYPE_GPU_KERNEL_SHARED_ARRAY_MAP);",
                "    __uint(max_entries, 1);",
                "    __type(key, u32);",
                "    __type(value, s64);",
                "    __uint(map_flags, BPF_F_MMAPABLE);",
                "} pye_launch_clock_offset SEC(\".maps\");",
                "",
            ]
        )
    if want_launch_count:
        prologue.extend(
            [
                "struct {",
                "    __uint(type, BPF_MAP_TYPE_ARRAY);",
                f"    __uint(max_entries, {kernel_count});",
                "    __type(key, u32);",
                "    __type(value, u64);",
                "} pye_launch_count SEC(\".maps\");",
                "",
            ]
        )
    sections: List[str] = []

    if want_launch_latency:
        sections.append(
            "\n".join(
                [
                    "SEC(\"uprobe\")",
                    "int BPF_KPROBE(launch_latency_uprobe, const void *func, u64 gridDim, u64 blockDim)",
                    "{",
                    "    u32 key = 0;",
                    "    u64 ts_calibrated = bpf_ktime_get_ns();",
                    "    bpf_map_update_elem(&pye_launch_uprobe_ts, &key, &ts_calibrated, BPF_ANY);",
                    "    return 0;",
                    "}",
                ]
            )
        )

    for idx, kernel in enumerate(kernels):
        timing_key_expr = (
            f"(((u64){idx} & 0xffffULL) << 48) "
            "| ((bx & 0xffffffULL) << 24) | (tx & 0xffffffULL)"
        )

        if want_timing or want_launch_latency:
            enter_lines: List[str] = [
                f"SEC(\"kprobe/{kernel}\")",
                f"int cuda__pye_enter_{idx}(void)",
                "{",
                "    u64 bx = 0, by = 0, bz = 0;",
                "    u64 tx = 0, ty = 0, tz = 0;",
                "    bpf_get_block_idx(&bx, &by, &bz);",
                "    bpf_get_thread_idx(&tx, &ty, &tz);",
                f"    if ({sample_guard})",
                "        return 0;",
            ]

            if want_timing:
                enter_lines.extend(
                    [
                        f"    u64 key = {timing_key_expr};",
                        "    u64 ts = bpf_get_globaltimer();",
                        "    bpf_map_update_elem(&pye_timing_start, &key, &ts, BPF_ANY);",
                    ]
                )

            if want_launch_latency:
                if not want_timing:
                    enter_lines.append("    u64 ts = bpf_get_globaltimer();")
                enter_lines.extend(
                    [
                        "    if (tx != 0 || ty != 0 || tz != 0)",
                        "        return 0;",
                        "    u32 launch_key = 0;",
                        "    u64 *cpu_ts = bpf_map_lookup_elem(&pye_launch_uprobe_ts, &launch_key);",
                        "    if (cpu_ts && *cpu_ts != 0) {",
                        "        u64 launch_ts = bpf_get_globaltimer();",
                        "        if (launch_ts <= *cpu_ts)",
                        "            return 0;",
                        "        u64 delta = launch_ts - *cpu_ts;",
                        f"        bpf_printk(\"PYE|launch_latency|{kernel}|%llu\\n\", delta);",
                        "    }",
                    ]
                )

            enter_lines.extend(["    return 0;", "}"])
            sections.append("\n".join(enter_lines))

        exit_lines: List[str] = [
            f"SEC(\"kretprobe/{kernel}\")",
            f"int cuda__pye_exit_{idx}(void)",
            "{",
            "    u64 bx = 0, by = 0, bz = 0;",
            "    u64 tx = 0, ty = 0, tz = 0;",
            "    bpf_get_block_idx(&bx, &by, &bz);",
            "    bpf_get_thread_idx(&tx, &ty, &tz);",
            f"    if ({sample_guard})",
            "        return 0;",
            "    u64 ts = bpf_get_globaltimer();",
        ]

        if want_timing:
            exit_lines.extend(
                [
                    f"    u64 key = {timing_key_expr};",
                    "    u64 *start = bpf_map_lookup_elem(&pye_timing_start, &key);",
                    "    if (start) {",
                    "        u64 delta = ts - *start;",
                    "        bpf_map_delete_elem(&pye_timing_start, &key);",
                    f"        bpf_printk(\"PYE|timing|{kernel}|%llu\\n\", delta);",
                    "    }",
                ]
            )

        if want_exit_trace:
            exit_lines.append(f"    bpf_printk(\"PYE|exit|{kernel}|%llu|%llu\\n\", tx, ts);")

        if want_launch_count:
            exit_lines.extend(
                [
                    f"    u32 kidx_count = {idx};",
                    "    u64 *launch_cnt_ptr = bpf_map_lookup_elem(&pye_launch_count, &kidx_count);",
                    "    if (launch_cnt_ptr)",
                    "        __atomic_add_fetch(launch_cnt_ptr, 1, __ATOMIC_SEQ_CST);",
                ]
            )

        exit_lines.extend(["    return 0;", "}"])
        sections.append("\n".join(exit_lines))

    return "\n".join(prologue + sections + ["", "char LICENSE[] SEC(\"license\") = \"GPL\";"])
