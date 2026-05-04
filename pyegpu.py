#!/usr/bin/env python3
import argparse
import errno
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from pyegpu_lib.output import format_report
from pyegpu_lib.profilers import build_registry
from pyegpu_lib.runtime import RuntimeConfig, RuntimeErrorWithLogs, run_profile_once
from pyegpu_lib.symbols import (
    KernelSymbol,
    detect_cuda_linkage_issue,
    discover_kernels,
    select_kernels,
)


_LAUNCH_REGISTRY_VERSION = 1
_MAX_TRACKED_LAUNCHES = 2048


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _state_dir() -> Path:
    state_home = os.environ.get("XDG_STATE_HOME")
    if state_home:
        return Path(state_home) / "pyegpu"
    return Path.home() / ".local" / "state" / "pyegpu"


def _launch_registry_path() -> Path:
    return _state_dir() / "launch_registry.json"


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError as exc:
        return exc.errno != errno.ESRCH
    return True


def _load_launch_registry() -> Dict[str, Any]:
    path = _launch_registry_path()
    empty = {"version": _LAUNCH_REGISTRY_VERSION, "launches": []}
    if not path.exists():
        return empty

    try:
        data = json.loads(path.read_text())
    except Exception:
        return empty

    if not isinstance(data, dict):
        return empty

    launches = data.get("launches")
    if not isinstance(launches, list):
        launches = []
    return {
        "version": _LAUNCH_REGISTRY_VERSION,
        "launches": launches,
    }


def _save_launch_registry(registry: Dict[str, Any]) -> None:
    state_dir = _state_dir()
    state_dir.mkdir(parents=True, exist_ok=True)
    _launch_registry_path().write_text(json.dumps(registry, indent=2))


def _refresh_launch_registry(registry: Dict[str, Any]) -> bool:
    launches = registry.setdefault("launches", [])
    changed = False
    now = _now_utc_iso()

    for entry in launches:
        if not isinstance(entry, dict):
            continue
        if entry.get("exited_at") is not None:
            continue
        pid = entry.get("pid")
        if not isinstance(pid, int):
            continue
        if not _pid_is_alive(pid):
            entry["exited_at"] = now
            entry.setdefault("return_code", None)
            changed = True

    if len(launches) > _MAX_TRACKED_LAUNCHES:
        registry["launches"] = launches[-_MAX_TRACKED_LAUNCHES:]
        changed = True

    return changed


def _record_launch(
    *,
    pid: int,
    command: Sequence[str],
    source: str,
    mask: Optional[str],
    smctrl_root: Optional[Path],
) -> None:
    registry = _load_launch_registry()
    _refresh_launch_registry(registry)

    launches: List[Dict[str, Any]] = registry.setdefault("launches", [])
    launches.append(
        {
            "pid": pid,
            "source": source,
            "launched_at": _now_utc_iso(),
            "exited_at": None,
            "return_code": None,
            "command": list(command),
            "mask": mask,
            "smctrl_root": str(smctrl_root) if smctrl_root else None,
            "mask_updates": [],
        }
    )
    if len(launches) > _MAX_TRACKED_LAUNCHES:
        registry["launches"] = launches[-_MAX_TRACKED_LAUNCHES:]

    _save_launch_registry(registry)


def _mark_launch_exit(pid: int, return_code: Optional[int]) -> None:
    registry = _load_launch_registry()
    changed = _refresh_launch_registry(registry)

    for entry in reversed(registry.get("launches", [])):
        if not isinstance(entry, dict):
            continue
        if entry.get("pid") != pid:
            continue
        needs_update = entry.get("exited_at") is None or entry.get("return_code") is None
        if needs_update:
            if entry.get("exited_at") is None:
                entry["exited_at"] = _now_utc_iso()
            entry["return_code"] = return_code
            changed = True
        break

    if changed:
        _save_launch_registry(registry)


def _record_mask_update(pid: int, mask: str, success: bool) -> None:
    registry = _load_launch_registry()
    changed = _refresh_launch_registry(registry)

    for entry in reversed(registry.get("launches", [])):
        if not isinstance(entry, dict):
            continue
        if entry.get("pid") != pid:
            continue
        updates = entry.setdefault("mask_updates", [])
        if isinstance(updates, list):
            updates.append(
                {
                    "at": _now_utc_iso(),
                    "mask": mask,
                    "success": success,
                }
            )
        if success:
            entry["mask"] = mask
        changed = True
        break

    if changed:
        _save_launch_registry(registry)


def _is_active_tool_launch(pid: int) -> bool:
    registry = _load_launch_registry()
    changed = _refresh_launch_registry(registry)

    known = False
    for entry in reversed(registry.get("launches", [])):
        if not isinstance(entry, dict):
            continue
        if entry.get("pid") != pid:
            continue
        known = entry.get("exited_at") is None
        break

    if changed:
        _save_launch_registry(registry)
    return known


def parse_profile_argv(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="pyegpu profile")
    parser.add_argument("profilers", nargs="+", help="Profiler names")
    parser.add_argument(
        "--verbose-profiler",
        action="append",
        default=[],
        metavar="NAME",
        help="Enable verbose runtime output for a profiler (repeatable, or use 'all')",
    )
    parser.add_argument("-d", "--duration", type=float, default=None)
    parser.add_argument("-f", "--format", choices=["text", "csv", "json"], default="text")
    parser.add_argument("-o", "--output", default=None)
    parser.add_argument("--bpftime-root", default="./bpftime")
    parser.add_argument("-k", "--kernels", nargs="*", default=[])
    parser.add_argument("--list-kernels", action="store_true")
    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Skip CUDA linkage and kernel discovery sanity checks. "
            "Requires --kernels and only works with profilers marked safe for manual mode."
        ),
    )
    parser.add_argument("--startup-timeout", type=float, default=20.0)
    parser.add_argument("--startup-grace", type=float, default=1.5)
    parser.add_argument(
        "--preserve-artifacts",
        action="store_true",
        help="Keep generated eBPF source/build artifacts instead of cleaning up",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate/build profiler eBPF program but do not run the target application",
    )
    parser.add_argument(
        "--mask",
        default=None,
        help="TPC enable mask as hex (for example: 0xff) for profiled app launch",
    )
    parser.add_argument(
        "--smctrl-root",
        default="./libsmctrl",
        help="Path to libsmctrl directory containing nvtaskset and libcuda.so.1 wrapper",
    )
    parser.add_argument(
        "--no-build",
        action="store_true",
        help="Do not auto-build nvtaskset/libcuda.so.1 if missing",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show phase timings and other diagnostic details in the report",
    )

    if "--" in argv:
        idx = argv.index("--")
        args = parser.parse_args(list(argv[:idx]))
        args.command = list(argv[idx + 1 :])
    else:
        args = parser.parse_args(list(argv))
        args.command = []

    return args


def parse_run_argv(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="pyegpu run")
    parser.add_argument(
        "--mask",
        required=True,
        help="TPC enable mask as hex (for example: 0xff)",
    )
    parser.add_argument(
        "--smctrl-root",
        default="./libsmctrl",
        help="Path to libsmctrl directory containing nvtaskset and libcuda.so.1 wrapper",
    )
    parser.add_argument(
        "--no-build",
        action="store_true",
        help="Do not auto-build nvtaskset/libcuda.so.1 if missing",
    )

    if "--" in argv:
        idx = argv.index("--")
        args = parser.parse_args(list(argv[:idx]))
        args.command = list(argv[idx + 1 :])
    else:
        args = parser.parse_args(list(argv))
        args.command = []

    return args


def parse_set_sm_mask_argv(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="pyegpu set-sm-mask")
    parser.add_argument("pid", type=int, help="Target PID")
    parser.add_argument("mask", help="TPC enable mask as hex (for example: 0xff)")
    parser.add_argument(
        "--smctrl-root",
        default="./libsmctrl",
        help="Path to libsmctrl directory containing nvtaskset and libcuda.so.1 wrapper",
    )
    parser.add_argument(
        "--no-build",
        action="store_true",
        help="Do not auto-build nvtaskset/libcuda.so.1 if missing",
    )
    return parser.parse_args(list(argv))


def cmd_list() -> int:
    registry = build_registry()
    print("Available profilers:\n")
    for name, profiler in registry.items():
        print(f"{name:20} {profiler.info.description}")
    return 0


def cmd_profile(argv: Sequence[str]) -> int:
    args = parse_profile_argv(argv)
    base_registry = build_registry()

    unknown = [p for p in args.profilers if p not in base_registry]
    if unknown:
        print(f"Unknown profiler(s): {', '.join(unknown)}", file=sys.stderr)
        return 2

    unknown_verbose = [
        p for p in args.verbose_profiler if p != "all" and p not in base_registry
    ]
    if unknown_verbose:
        print(
            f"Unknown profiler(s) in --verbose-profiler: {', '.join(unknown_verbose)}",
            file=sys.stderr,
        )
        return 2

    verbose_set = set(args.verbose_profiler)
    verbose_all = "all" in verbose_set
    verbose_overrides = {
        name: (name in verbose_set) or (verbose_all and name in args.profilers)
        for name in base_registry
    }

    if args.force:
        unsafe = [
            name
            for name in args.profilers
            if not base_registry[name].info.manual_mode_safe
        ]
        if unsafe:
            print(
                "--force cannot be used with profiler(s) that are not manual-mode safe: "
                f"{', '.join(unsafe)}",
                file=sys.stderr,
            )
            return 2

    registry = build_registry(verbose_overrides=verbose_overrides)

    if not args.command and not args.list_kernels:
        print("profile requires a command after --", file=sys.stderr)
        return 2

    command = args.command
    profiled_command = list(command)
    app_env_overrides: Dict[str, str] = {}
    kernels = []
    if command:
        binary = command[0]
        if args.force:
            print(
                "[pyegpu] warning: --force enabled; skipping CUDA linkage and kernel discovery checks. "
                "All bets are off; provide valid mangled kernel symbols yourself.",
                file=sys.stderr,
            )
            if args.list_kernels:
                print("--list-kernels is not available with --force (discovery is disabled).", file=sys.stderr)
                return 2
            if not args.kernels:
                print("--force requires explicit --kernels values.", file=sys.stderr)
                return 2

            kernels = [
                KernelSymbol(mangled=name.strip(), demangled=name.strip())
                for name in args.kernels
                if name.strip()
            ]
            if not kernels:
                print("--force requires non-empty --kernels values.", file=sys.stderr)
                return 2
        else:
            try:
                linkage_issue = detect_cuda_linkage_issue(binary)
            except Exception as exc:
                print(f"CUDA linkage check failed: {exc}", file=sys.stderr)
                linkage_issue = None
            if linkage_issue:
                print(f"Unsupported target binary linkage: {linkage_issue}", file=sys.stderr)
                return 2

            try:
                discovered = discover_kernels(binary)
            except Exception as exc:
                print(f"Kernel discovery failed: {exc}", file=sys.stderr)
                discovered = []

            if args.list_kernels:
                if not discovered:
                    print("No kernels discovered.")
                    return 0
                for item in discovered:
                    print(f"{item.demangled}\n  mangled: {item.mangled}")
                return 0

            kernels = select_kernels(discovered, args.kernels)
            if not kernels:
                if args.kernels:
                    print("No kernels matched requested names.", file=sys.stderr)
                else:
                    print("No CUDA kernels discovered in target command binary.", file=sys.stderr)
                return 2

    selected_mask = None
    smctrl_root: Optional[Path] = None
    if args.mask:
        if not _is_valid_hex_mask(args.mask):
            print(f"Invalid --mask value: {args.mask}", file=sys.stderr)
            return 2
        if _is_zero_hex_mask(args.mask):
            print("Invalid --mask value: 0x0 is not allowed.", file=sys.stderr)
            return 2

        selected_mask = args.mask if args.mask.lower().startswith("0x") else f"0x{args.mask}"
        smctrl_root = Path(args.smctrl_root).resolve()
        if not smctrl_root.exists():
            print(f"libsmctrl root not found: {smctrl_root}", file=sys.stderr)
            return 2

        try:
            nvtaskset_bin, _wrapper_so = _ensure_smctrl_tools(smctrl_root, allow_build=not args.no_build)
        except Exception as exc:
            print(f"libsmctrl setup failed: {exc}", file=sys.stderr)
            return 1

        prev_ld_path = os.environ.get("LD_LIBRARY_PATH", "")
        app_env_overrides["LD_LIBRARY_PATH"] = f"{smctrl_root}:{prev_ld_path}" if prev_ld_path else str(smctrl_root)
        profiled_command = [str(nvtaskset_bin), selected_mask, "--", *command]
        print(f"[pyegpu] applying TPC enable mask {selected_mask} via nvtaskset")

    selected_mangled = [k.mangled for k in kernels]

    def _on_profile_app_started(pid: int) -> None:
        _record_launch(
            pid=pid,
            command=command,
            source="profile",
            mask=selected_mask,
            smctrl_root=smctrl_root,
        )

    config = RuntimeConfig(
        bpftime_root=Path(args.bpftime_root).resolve(),
        startup_timeout_sec=args.startup_timeout,
        startup_grace_sec=args.startup_grace,
        app_env_overrides=app_env_overrides or None,
        app_started_callback=_on_profile_app_started,
        preserve_artifacts=args.preserve_artifacts,
        dry_run=args.dry_run,
    )

    selected_profilers = [registry[name] for name in args.profilers]
    print("[pyegpu] generating profiler eBPF programs for selected profilers")

    try:
        run = run_profile_once(
            profilers=selected_profilers,
            kernels=selected_mangled,
            command=profiled_command,
            config=config,
            duration=args.duration,
        )
    except RuntimeErrorWithLogs as exc:
        print(f"Profiler runtime error: {exc}", file=sys.stderr)
        if exc.logs:
            print(exc.logs, file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Profiler failed: {exc}", file=sys.stderr)
        return 1

    app_pid = run.get("app_pid")
    if isinstance(app_pid, int) and app_pid > 0:
        _mark_launch_exit(app_pid, run.get("app_return_code"))

    report: Dict = {
        "tool": "pyegpu",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "command": command,
        "launch_options": {
            "mask": selected_mask,
        },
        "kernels": [{"mangled": k.mangled, "demangled": k.demangled} for k in kernels],
        "profiler_options": {
            p.name: {
                "verbose": p.verbose,
                "output_kind": p.output_kind().value,
            }
            for p in selected_profilers
        },
        "run": run,
    }

    rendered = format_report(report, args.format, verbose=args.verbose)
    if args.output:
        Path(args.output).write_text(rendered)
        print(f"Wrote report to {args.output}")
    else:
        print(rendered)

    return 0


def cmd_report(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="pyegpu report")
    parser.add_argument("input")
    parser.add_argument("-f", "--format", choices=["text", "csv", "json"], default="text")
    parser.add_argument("-o", "--output", default=None)
    args = parser.parse_args(list(argv))

    data = json.loads(Path(args.input).read_text())
    rendered = format_report(data, args.format)

    if args.output:
        Path(args.output).write_text(rendered)
        print(f"Wrote report to {args.output}")
    else:
        print(rendered)

    return 0


def _is_valid_hex_mask(mask: str) -> bool:
    value = mask[2:] if mask.lower().startswith("0x") else mask
    if not value:
        return False
    return all(ch in "0123456789abcdefABCDEF" for ch in value)


def _is_zero_hex_mask(mask: str) -> bool:
    value = mask[2:] if mask.lower().startswith("0x") else mask
    if not value:
        return False
    return all(ch == "0" for ch in value)


def _ensure_smctrl_tools(smctrl_root: Path, allow_build: bool) -> tuple[Path, Path]:
    nvtaskset_bin = smctrl_root / "nvtaskset"
    wrapper_so = smctrl_root / "libcuda.so.1"

    if nvtaskset_bin.exists() and wrapper_so.exists() and os.access(nvtaskset_bin, os.X_OK):
        return nvtaskset_bin, wrapper_so

    if not allow_build:
        raise RuntimeError(
            "Missing libsmctrl runtime files. Run `make -C libsmctrl nvtaskset libcuda.so.1` "
            "or remove --no-build."
        )

    if not (smctrl_root / "Makefile").exists():
        raise RuntimeError(f"No Makefile found in libsmctrl root: {smctrl_root}")

    print("[pyegpu] building libsmctrl nvtaskset and wrapper", flush=True)
    proc = subprocess.run(
        ["make", "-C", str(smctrl_root), "nvtaskset", "libcuda.so.1"],
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "failed to build libsmctrl runtime components\n"
            + (proc.stdout or "")
            + "\n"
            + (proc.stderr or "")
        )

    if not (nvtaskset_bin.exists() and wrapper_so.exists() and os.access(nvtaskset_bin, os.X_OK)):
        raise RuntimeError("libsmctrl build completed but nvtaskset/libcuda.so.1 not found")

    return nvtaskset_bin, wrapper_so


def cmd_run(argv: Sequence[str]) -> int:
    args = parse_run_argv(argv)

    if not args.command:
        print("run requires a command after --", file=sys.stderr)
        return 2

    if not _is_valid_hex_mask(args.mask):
        print(f"Invalid --mask value: {args.mask}", file=sys.stderr)
        return 2
    if _is_zero_hex_mask(args.mask):
        print("Invalid --mask value: 0x0 is not allowed.", file=sys.stderr)
        return 2

    mask = args.mask if args.mask.lower().startswith("0x") else f"0x{args.mask}"
    smctrl_root = Path(args.smctrl_root).resolve()
    if not smctrl_root.exists():
        print(f"libsmctrl root not found: {smctrl_root}", file=sys.stderr)
        return 2

    try:
        nvtaskset_bin, _wrapper_so = _ensure_smctrl_tools(smctrl_root, allow_build=not args.no_build)
    except Exception as exc:
        print(f"libsmctrl setup failed: {exc}", file=sys.stderr)
        return 1

    env = os.environ.copy()
    prev_ld_path = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{smctrl_root}:{prev_ld_path}" if prev_ld_path else str(smctrl_root)

    run_cmd = [str(nvtaskset_bin), mask, "--", *args.command]
    print(f"[pyegpu] running with TPC enable mask {mask} via nvtaskset", flush=True)

    try:
        proc = subprocess.Popen(run_cmd, env=env)
    except FileNotFoundError as exc:
        print(f"Failed to launch command: {exc}", file=sys.stderr)
        return 1

    print(f"[pyegpu] application PID {proc.pid}", flush=True)
    _record_launch(
        pid=proc.pid,
        command=args.command,
        source="run",
        mask=mask,
        smctrl_root=smctrl_root,
    )

    return_code = proc.wait()
    _mark_launch_exit(proc.pid, return_code)
    return int(return_code)


def cmd_set_sm_mask(argv: Sequence[str]) -> int:
    args = parse_set_sm_mask_argv(argv)

    if args.pid <= 0:
        print(f"Invalid PID: {args.pid}", file=sys.stderr)
        return 2

    if not _is_valid_hex_mask(args.mask):
        print(f"Invalid mask value: {args.mask}", file=sys.stderr)
        return 2
    if _is_zero_hex_mask(args.mask):
        print("Invalid mask value: 0x0 is not allowed.", file=sys.stderr)
        return 2

    mask = args.mask if args.mask.lower().startswith("0x") else f"0x{args.mask}"
    smctrl_root = Path(args.smctrl_root).resolve()
    if not smctrl_root.exists():
        print(f"libsmctrl root not found: {smctrl_root}", file=sys.stderr)
        return 2

    try:
        nvtaskset_bin, _wrapper_so = _ensure_smctrl_tools(smctrl_root, allow_build=not args.no_build)
    except Exception as exc:
        print(f"libsmctrl setup failed: {exc}", file=sys.stderr)
        return 1

    if not _is_active_tool_launch(args.pid):
        print(
            "Warning: target PID was not launched by pyegpu; cannot guarantee the SM mask update took effect.",
            file=sys.stderr,
        )

    env = os.environ.copy()
    prev_ld_path = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{smctrl_root}:{prev_ld_path}" if prev_ld_path else str(smctrl_root)

    print(f"[pyegpu] updating PID {args.pid} to TPC enable mask {mask} via nvtaskset", flush=True)
    proc = subprocess.run([str(nvtaskset_bin), "-p", mask, str(args.pid)], env=env)
    _record_mask_update(args.pid, mask, success=(proc.returncode == 0))
    return int(proc.returncode)


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="pyegpu")
    parser.add_argument("command", choices=["list", "profile", "report", "run", "set-sm-mask"])
    parser.add_argument("args", nargs=argparse.REMAINDER)
    ns = parser.parse_args(list(argv))

    if ns.command == "list":
        return cmd_list()
    if ns.command == "profile":
        return cmd_profile(ns.args)
    if ns.command == "report":
        return cmd_report(ns.args)
    if ns.command == "run":
        return cmd_run(ns.args)
    if ns.command == "set-sm-mask":
        return cmd_set_sm_mask(ns.args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
