import csv
import io
import json
from typing import Dict


def format_text(report: Dict, verbose: bool = False) -> str:
    run = report.get("run", {})
    lines = []
    lines.append("pyegpu profile report")
    lines.append("")
    lines.append(f"Command: {' '.join(report.get('command', []))}")
    lines.append(f"Kernels: {len(report.get('kernels', []))}")
    lines.append(f"Profilers: {', '.join(run.get('profiler_names', []))}")
    lines.append(f"app_return_code: {run.get('app_return_code')}")
    lines.append(f"timed_out: {run.get('timed_out')}")
    if verbose:
        phase_timings = run.get("phase_timings_sec", {})
        if phase_timings:
            lines.append("Phase Timings (sec):")
            for key, value in phase_timings.items():
                lines.append(f"  {key}: {value:.6f}")
    lines.append("")

    results = run.get("results", {})
    for profiler_name, pdata in results.items():
        lines.append(f"Profiler: {profiler_name}")
        summary = pdata.get("summary", {})
        for key, value in summary.items():
            lines.append(f"  {key}: {value}")

        kernel_rows = pdata.get("kernels", [])
        if profiler_name == "sm_occupancy" and isinstance(kernel_rows, list) and kernel_rows:
            lines.append("  per_kernel_sm_usage:")
            for row in kernel_rows:
                if not isinstance(row, dict):
                    continue
                lines.append(
                    "    "
                    f"kernel={row.get('kernel', 'unknown')},"
                    f"launches={row.get('launches', 0)},"
                    f"avg_sms_per_launch={row.get('avg_sms_per_launch', 0)},"
                    f"max_sms_per_launch={row.get('max_sms_per_launch', 0)},"
                    f"warps_per_block={row.get('warps_per_block', 0)},"
                    f"avg_occupancy_pct={row.get('avg_occupancy_pct', 0)}"
                )

        if profiler_name == "launch_latency" and isinstance(kernel_rows, list) and kernel_rows:
            lines.append("  per_kernel_launch_latency:")
            for row in kernel_rows:
                if not isinstance(row, dict):
                    continue
                lines.append(
                    "    "
                    f"kernel={row.get('kernel', 'unknown')},"
                    f"count={row.get('count', 0)},"
                    f"avg_us={row.get('avg_us', 0)},"
                    f"p95_us={row.get('p95_us', 0)},"
                    f"min_ns={row.get('min_ns', 0)},"
                    f"max_ns={row.get('max_ns', 0)}"
                )

        kernels = pdata.get("kernels", [])
        if kernels and isinstance(kernels, list):
            has_hist = any(isinstance(k, dict) and isinstance(k.get("histogram"), list) for k in kernels)
            if has_hist:
                for kernel_data in kernels:
                    if not isinstance(kernel_data, dict):
                        continue
                    kernel_name = kernel_data.get("kernel", "unknown")
                    lines.append(f"  @{profiler_name}[{kernel_name}]:")
                    basis = kernel_data.get("flatten_basis")
                    if isinstance(basis, dict):
                        lines.append(
                            "    flatten_basis: "
                            f"max_x={basis.get('max_x', 0)}, "
                            f"max_y={basis.get('max_y', 0)}, "
                            f"max_z={basis.get('max_z', 0)}"
                        )
                    for row in kernel_data.get("histogram", [])[:80]:
                        if not isinstance(row, dict):
                            continue
                        idx = row.get("index", [0, 0, 0])
                        if not isinstance(idx, list) or len(idx) != 3:
                            idx = [0, 0, 0]
                        lines.append(
                            f"    [{row.get('flat_index', 0):>8}] ({idx[0]},{idx[1]},{idx[2]}) "
                            f"{row.get('count', 0):>8} |{row.get('bar', '')}"
                        )
                    if len(kernel_data.get("histogram", [])) > 80:
                        lines.append("    ...")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def format_csv(report: Dict) -> str:
    run = report.get("run", {})
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["profiler", "summary_key", "summary_value"])

    phase_timings = run.get("phase_timings_sec", {})
    for key, value in phase_timings.items():
        writer.writerow(["__phase_timings__", key, value])

    results = run.get("results", {})
    for profiler_name, pdata in results.items():
        summary = pdata.get("summary", {})
        if not summary:
            writer.writerow([profiler_name, "", ""])
            continue
        for key, value in summary.items():
            writer.writerow([profiler_name, key, value])

    return output.getvalue()


def format_report(report: Dict, fmt: str, verbose: bool = False) -> str:
    if fmt == "json":
        return json.dumps(report, indent=2)
    if fmt == "csv":
        return format_csv(report)
    return format_text(report, verbose=verbose)
