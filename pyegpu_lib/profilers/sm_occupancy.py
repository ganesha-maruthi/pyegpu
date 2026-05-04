import statistics
from typing import Dict, List, Optional, Sequence

from .base import Profiler, ProfilerInfo, ProfilerOutputKind
from .common import (
    _kernel_name,
    _parse_map_entries,
    _query_gpu_sm_occupancy_spec,
    _u32_le,
    _u64_le,
    _verbose_kv,
)

# Max launches we track per kernel. Must be large enough for the profiling run.
_MAX_LAUNCHES = 1024


class SmOccupancyProfiler(Profiler):
    info = ProfilerInfo(
        name="sm_occupancy",
        description="Measure per-kernel SM occupancy (SMs active per launch)",
    )

    def sampling_scope(self) -> str:
        return "per_block"

    def emit_bpf_sections(self, kernels: List[str]) -> str:
        num_kernels = max(1, len(kernels))
        total_bitmap_slots = num_kernels * _MAX_LAUNCHES

        sections = [
            f"""
#define PYE_SMOCC_MAX_LAUNCHES {_MAX_LAUNCHES}
#define PYE_SMOCC_NUM_KERNELS {num_kernels}

/* Per-kernel launch counter. Index = kernel_idx, value = next launch index. */
struct {{
    __uint(type, BPF_MAP_TYPE_GPU_KERNEL_SHARED_ARRAY_MAP);
    __uint(max_entries, {num_kernels});
    __type(key, u32);
    __type(value, u64);
    __uint(map_flags, BPF_F_MMAPABLE);
}} pye_smocc_launch_ctr SEC(".maps");

/* Per-launch SM bitmaps. Index = kernel_idx * MAX_LAUNCHES + launch_id.
   Each bit in the u64 represents one SM (supports up to 64 SMs). */
struct {{
    __uint(type, BPF_MAP_TYPE_GPU_KERNEL_SHARED_ARRAY_MAP);
    __uint(max_entries, {total_bitmap_slots});
    __type(key, u32);
    __type(value, u64);
    __uint(map_flags, BPF_F_MMAPABLE);
}} pye_smocc_bitmaps SEC(".maps");

/* Per-launch block count. Same index as bitmaps. */
struct {{
    __uint(type, BPF_MAP_TYPE_GPU_KERNEL_SHARED_ARRAY_MAP);
    __uint(max_entries, {total_bitmap_slots});
    __type(key, u32);
    __type(value, u64);
    __uint(map_flags, BPF_F_MMAPABLE);
}} pye_smocc_blk_cnt SEC(".maps");

/* Per-kernel warps-per-block. Index = kernel_idx. */
struct {{
    __uint(type, BPF_MAP_TYPE_GPU_KERNEL_SHARED_ARRAY_MAP);
    __uint(max_entries, {num_kernels});
    __type(key, u32);
    __type(value, u64);
    __uint(map_flags, BPF_F_MMAPABLE);
}} pye_smocc_wpb SEC(".maps");
"""
        ]

        for idx, kernel in enumerate(kernels):
            sections.append(
                f"""
SEC("kprobe/{kernel}")
int cuda__smocc_enter_{idx}(void)
{{
    u64 bx = 0, by = 0, bz = 0;
    u64 tx = 0, ty = 0, tz = 0;
    bpf_get_block_idx(&bx, &by, &bz);
    bpf_get_thread_idx(&tx, &ty, &tz);
    /* Sample only thread (0,0,0) per block */
    if (tx != 0 || ty != 0 || tz != 0)
        return 0;

    u32 sm = (u32)bpf_get_sm_id();
    if (sm >= 64)
        return 0;

    u32 kidx = {idx};
    u64 launch_id;

    if (bx == 0 && by == 0 && bz == 0) {{
        /* Block 0: atomically increment launch counter to claim slot */
        u64 *ctr = bpf_map_lookup_elem(&pye_smocc_launch_ctr, &kidx);
        if (!ctr)
            return 0;
        launch_id = __atomic_fetch_add(ctr, 1, __ATOMIC_RELAXED);

        /* Store warps-per-block (only needs to happen once, idempotent) */
        u64 bdx = 0, bdy = 0, bdz = 0;
        bpf_get_block_dim(&bdx, &bdy, &bdz);
        u64 threads = bdx * bdy * bdz;
        u64 wpb = (threads + 31) / 32;
        u64 *wpb_ptr = bpf_map_lookup_elem(&pye_smocc_wpb, &kidx);
        if (wpb_ptr) {{
            u64 cur = __atomic_fetch_add(wpb_ptr, 0, __ATOMIC_RELAXED);
            if (cur == 0)
                __atomic_fetch_add(wpb_ptr, wpb, __ATOMIC_RELAXED);
        }}
    }} else {{
        /* Other blocks: read current counter - 1 (same launch as block 0) */
        u64 *ctr = bpf_map_lookup_elem(&pye_smocc_launch_ctr, &kidx);
        if (!ctr)
            return 0;
        u64 raw = __atomic_fetch_add(ctr, 0, __ATOMIC_RELAXED);
        launch_id = (raw > 0) ? raw - 1 : 0;
    }}

    if (launch_id >= PYE_SMOCC_MAX_LAUNCHES)
        return 0;

    u32 bmap_idx = kidx * PYE_SMOCC_MAX_LAUNCHES + (u32)launch_id;

    /* Count this block */
    u64 *cnt = bpf_map_lookup_elem(&pye_smocc_blk_cnt, &bmap_idx);
    if (cnt)
        __atomic_fetch_add(cnt, 1, __ATOMIC_RELAXED);

    /* Mark SM bit */
    u64 *bitmap = bpf_map_lookup_elem(&pye_smocc_bitmaps, &bmap_idx);
    if (bitmap) {{
        u64 sm_bit = 1ULL << sm;
        __atomic_fetch_or(bitmap, sm_bit, __ATOMIC_RELAXED);
    }}
    return 0;
}}
"""
            )

        return "\n".join(sections)

    def output_kind(self) -> ProfilerOutputKind:
        return ProfilerOutputKind.END_OF_RUN_MAP

    def allow_verbose_map_dump(self) -> bool:
        return True

    def parse_server_log(
        self,
        log_text: str,
        kernel_names: Optional[Sequence[str]] = None,
    ) -> Dict:
        gpu_spec = _query_gpu_sm_occupancy_spec()
        reported_total_sms = gpu_spec.get("total_sms")
        total_sms = (
            int(reported_total_sms)
            if isinstance(reported_total_sms, int) and reported_total_sms > 0
            else 0
        )
        max_warps_per_sm = 64  # hardware limit for modern NVIDIA GPUs

        maps = _parse_map_entries(log_text)
        num_kernels = len(kernel_names) if kernel_names else 1

        # Parse launch counter to know how many launches per kernel
        launch_counts: Dict[int, int] = {}
        for key_raw, value_raw in maps.get("pye_smocc_launch_ctr", []):
            kidx = _u32_le(key_raw)
            count = _u64_le(value_raw)
            if kidx < num_kernels and count > 0:
                launch_counts[kidx] = min(int(count), _MAX_LAUNCHES)

        # Parse warps-per-block per kernel
        wpb_by_kernel: Dict[int, int] = {}
        for key_raw, value_raw in maps.get("pye_smocc_wpb", []):
            kidx = _u32_le(key_raw)
            wpb = _u64_le(value_raw)
            if kidx < num_kernels and wpb > 0:
                wpb_by_kernel[kidx] = int(wpb)

        # Parse block counts per (kernel, launch)
        blk_cnt_by_launch: Dict[int, Dict[int, int]] = {}  # kernel_idx -> {launch_id: count}
        for key_raw, value_raw in maps.get("pye_smocc_blk_cnt", []):
            idx = _u32_le(key_raw)
            cnt = _u64_le(value_raw)
            if cnt == 0:
                continue
            kernel_idx = idx // _MAX_LAUNCHES
            launch_id = idx % _MAX_LAUNCHES
            if kernel_idx >= num_kernels:
                continue
            blk_cnt_by_launch.setdefault(kernel_idx, {})[launch_id] = int(cnt)

        # Parse bitmaps: index = kernel_idx * MAX_LAUNCHES + launch_id
        bitmaps_by_kernel: Dict[int, List[int]] = {}  # kernel_idx -> [popcount per launch]
        bitmap_by_launch: Dict[int, Dict[int, int]] = {}  # kernel_idx -> {launch_id: popcount}
        for key_raw, value_raw in maps.get("pye_smocc_bitmaps", []):
            idx = _u32_le(key_raw)
            bitmap = _u64_le(value_raw)
            if bitmap == 0:
                continue
            kernel_idx = idx // _MAX_LAUNCHES
            launch_id = idx % _MAX_LAUNCHES
            if kernel_idx >= num_kernels:
                continue
            sm_count = bin(bitmap).count("1")
            bitmaps_by_kernel.setdefault(kernel_idx, []).append(sm_count)
            bitmap_by_launch.setdefault(kernel_idx, {})[launch_id] = sm_count

        all_sms_observed: set = set()
        for key_raw, value_raw in maps.get("pye_smocc_bitmaps", []):
            bitmap = _u64_le(value_raw)
            for bit in range(64):
                if bitmap & (1 << bit):
                    all_sms_observed.add(bit)

        kernel_rows: List[Dict] = []
        for kidx in sorted(set(list(launch_counts.keys()) + list(bitmaps_by_kernel.keys()))):
            sm_counts_per_launch = bitmaps_by_kernel.get(kidx, [])
            num_launches = launch_counts.get(kidx, len(sm_counts_per_launch))
            if not sm_counts_per_launch:
                continue
            avg_sms = round(statistics.fmean(sm_counts_per_launch), 1)
            max_sms = max(sm_counts_per_launch)

            # Compute achieved warp occupancy per observed launch
            wpb = wpb_by_kernel.get(kidx, 1)
            launch_bitmaps = bitmap_by_launch.get(kidx, {})
            launch_blks = blk_cnt_by_launch.get(kidx, {})
            occupancies: List[float] = []
            for lid, active_sms in launch_bitmaps.items():
                if active_sms == 0:
                    continue
                blocks = launch_blks.get(lid, 0)
                total_warps = blocks * wpb
                # Cap warps per SM at hardware max
                avg_warps_per_sm = total_warps / active_sms
                capped = min(avg_warps_per_sm, max_warps_per_sm)
                occ_pct = capped / max_warps_per_sm * 100.0
                occupancies.append(occ_pct)

            avg_occ = round(statistics.fmean(occupancies), 1) if occupancies else 0.0

            kernel_rows.append(
                {
                    "kernel": _kernel_name(kernel_names, kidx),
                    "launches": num_launches,
                    "avg_sms_per_launch": avg_sms,
                    "max_sms_per_launch": max_sms,
                    "warps_per_block": wpb,
                    "avg_occupancy_pct": avg_occ,
                }
            )

        return {
            "summary": {
                "sm_count_available": total_sms,
                "max_warps_per_sm": max_warps_per_sm,
                "sms_observed": len(all_sms_observed),
            },
            "kernels": kernel_rows,
        }

    def format_verbose_output(self, parsed_result: Dict) -> List[str]:
        lines: List[str] = []
        summary = parsed_result.get("summary", {})
        if isinstance(summary, dict):
            lines.append(_verbose_kv(profiler=self.name, record="summary", **summary))
        for row in parsed_result.get("kernels", []):
            if isinstance(row, dict):
                lines.append(_verbose_kv(profiler=self.name, record="kernel", **row))
        return lines
