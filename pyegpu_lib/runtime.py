import glob
import os
import re
import signal
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set

from pyegpu_lib.profilers import Profiler, ProfilerOutputKind, render_combined_bpf_source


_MAP_DECL_RE = re.compile(r"\}\s*([A-Za-z0-9_]+)\s+SEC\(\"\.maps\"\);")


@dataclass
class RuntimeConfig:
    bpftime_root: Path
    startup_timeout_sec: float = 20.0
    startup_grace_sec: float = 1.5
    server_shutdown_timeout_sec: float = 120.0
    app_env_overrides: Optional[Dict[str, str]] = None
    app_started_callback: Optional[Callable[[int], None]] = None
    preserve_artifacts: bool = False
    dry_run: bool = False


class RuntimeErrorWithLogs(RuntimeError):
    def __init__(self, message: str, logs: str = "") -> None:
        super().__init__(message)
        self.logs = logs


def _ensure_exists(path: Path, name: str) -> None:
    if not path.exists():
        raise RuntimeError(f"missing {name}: {path}")


def _cleanup_shm(shm_name: str) -> None:
    for suffix in [shm_name, f"sem.{shm_name}"]:
        p = Path("/dev/shm") / suffix
        try:
            p.unlink()
        except FileNotFoundError:
            pass
        except Exception:
            pass


def _build_workspace(bpftime_root: Path) -> Path:
    return bpftime_root / "example/gpu/cuda-counter"


def _tool_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _prepare_run_workspace(bpftime_root: Path, session_id: str) -> tuple[Path, Path]:
    source_workspace = _build_workspace(bpftime_root)
    _ensure_exists(source_workspace / "Makefile", "bpftime example Makefile")

    artifacts_root = _tool_root() / ".pyegpu-artifacts"
    artifacts_root.mkdir(parents=True, exist_ok=True)

    run_root = Path(tempfile.mkdtemp(prefix=f"run_{session_id}_", dir=str(artifacts_root)))
    synthetic_bpftime_root = run_root / "bpftime"
    synthetic_bpftime_root.mkdir(parents=True, exist_ok=True)

    third_party_src = bpftime_root / "third_party"
    _ensure_exists(third_party_src, "bpftime third_party directory")
    third_party_link = synthetic_bpftime_root / "third_party"
    third_party_link.symlink_to(third_party_src, target_is_directory=True)

    workspace = synthetic_bpftime_root / "example/gpu/cuda-counter"
    workspace.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_workspace / "Makefile", workspace / "Makefile")

    # Keep Makefile output under tool-local cache (not bpftime) to avoid
    # expensive full rebuilds in every random run directory.
    shared_output = artifacts_root / "cache-output"
    shared_output.mkdir(parents=True, exist_ok=True)
    (workspace / ".output").symlink_to(shared_output, target_is_directory=True)
    return workspace, run_root


def _cleanup_run_workspace(run_root: Path) -> None:
    try:
        shutil.rmtree(run_root)
    except Exception:
        pass


def _resolve_linked_libcudart(target_binary: str) -> Optional[str]:
    try:
        proc = subprocess.run(
            ["ldd", target_binary],
            text=True,
            capture_output=True,
            timeout=5,
            check=False,
        )
    except Exception:
        return None

    for line in proc.stdout.splitlines():
        match = re.search(r"\blibcudart(?:\.so[^\s]*)?\s*=>\s*(/[^\s]+)", line)
        if match:
            path = match.group(1)
            if Path(path).exists():
                return path
    return None


def _resolve_cuda_launch_symbol(target_binary: str) -> Optional[str]:
    # Prefer app-local wrapper symbol because many binaries call this helper,
    # which then invokes libcudart's cudaLaunchKernel internally.
    try:
        proc = subprocess.run(
            ["nm", target_binary],
            text=True,
            capture_output=True,
            timeout=5,
            check=False,
        )
    except Exception:
        return None

    preferred: Optional[str] = None
    fallback: Optional[str] = None
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        sym = parts[-1]
        if "cudaLaunchKernel" not in sym:
            continue
        if sym.startswith("_Z16cudaLaunchKernel"):
            preferred = sym
            break
        if fallback is None:
            fallback = sym

    return preferred or fallback


def _resolve_cuda_launch_offsets(target_binary: str) -> List[int]:
    try:
        proc = subprocess.run(
            ["nm", target_binary],
            text=True,
            capture_output=True,
            timeout=5,
            check=False,
        )
    except Exception:
        return []

    offsets: List[int] = []
    seen: Set[int] = set()
    for line in proc.stdout.splitlines():
        match = re.match(r"^\s*([0-9A-Fa-f]+)\s+([A-Za-z])\s+(\S+)", line)
        if not match:
            continue
        addr_hex, sym_type, sym_name = match.groups()
        if "cudaLaunchKernel" not in sym_name:
            continue
        if sym_type.lower() != "t":
            continue
        try:
            off = int(addr_hex, 16)
        except ValueError:
            continue
        if off <= 0 or off in seen:
            continue
        seen.add(off)
        offsets.append(off)

    offsets.sort()
    return offsets[:6]


def _render_bpf_source(profilers: Sequence[Profiler], kernels: List[str]) -> str:
    return render_combined_bpf_source(profilers, kernels)


def _sanitize_identifier(value: str) -> str:
    ident = re.sub(r"[^A-Za-z0-9_]", "_", value)
    if not ident:
        ident = "profiler"
    if ident[0].isdigit():
        ident = f"p_{ident}"
    return ident


def _namespace_module_bpf_source(
    profiler: Profiler,
    kernel_count: int,
    source: str,
    module_namespace: str,
) -> str:
    namespace = _sanitize_identifier(module_namespace)
    map_names = _profiler_map_names(profiler, kernel_count)

    token_pattern = re.compile(
        r"\b(?:cuda__pye_[A-Za-z0-9_]+|bpf_get_[A-Za-z0-9_]+|pye_[A-Za-z0-9_]+|LICENSE)\b"
    )
    token_matches = set(token_pattern.findall(source))

    replacements: Dict[str, str] = {}
    for token in token_matches:
        if token in map_names:
            continue
        if token == "LICENSE":
            replacements[token] = f"{namespace}_LICENSE"
        elif token.startswith("cuda__pye_"):
            replacements[token] = f"cuda__{namespace}_{token[len('cuda__'):]}"
        else:
            replacements[token] = f"{namespace}_{token}"

    if not replacements:
        return source

    replacement_pattern = re.compile(
        "|".join(
            re.escape(token)
            for token in sorted(replacements.keys(), key=len, reverse=True)
        )
    )
    return replacement_pattern.sub(lambda m: replacements[m.group(0)], source)


def _render_controller_bpf_source() -> str:
    return '''#define BPF_NO_GLOBAL_DATA
#include <vmlinux.h>
#include <bpf/bpf_helpers.h>

char LICENSE[] SEC("license") = "GPL";
'''


def _render_loader_source(
    module_app_names: Sequence[str],
    module_dump_maps: Sequence[bool],
    module_launch_latency_uprobe: Sequence[bool],
) -> str:
    includes = "\n".join([f'#include "./.output/{name}.skel.h"' for name in module_app_names])

    module_decl_lines: List[str] = []
    module_attach_lines: List[str] = []
    module_teardown_lines: List[str] = []
    for idx, name in enumerate(module_app_names):
        skel_var = f"skel_{idx}"
        module_decl_lines.extend(
            [
                f"    struct {name}_bpf *{skel_var} = NULL;",
                f"    struct bpf_link *launch_uprobe_link_{idx}_0 = NULL;",
                f"    struct bpf_link *launch_uprobe_link_{idx}_1 = NULL;",
                f"    struct bpf_link *launch_uprobe_link_{idx}_2 = NULL;",
                f"    struct bpf_link *launch_uprobe_link_{idx}_3 = NULL;",
                f"    struct bpf_link *launch_uprobe_link_{idx}_4 = NULL;",
                f"    struct bpf_link *launch_uprobe_link_{idx}_5 = NULL;",
            ]
        )

    for idx, name in enumerate(module_app_names):
        skel_var = f"skel_{idx}"
        module_attach_lines.extend(
            [
                f"    {skel_var} = {name}_bpf__open();",
                f"    if (!{skel_var}) {{",
                f"        fprintf(stderr, \"failed to open skeleton {name}\\n\");",
                "        err = 1;",
                "        goto done;",
                "    }",
                f"    err = {name}_bpf__load({skel_var});",
                "    if (err) {",
                f"        fprintf(stderr, \"failed to load skeleton {name}: %d\\n\", err);",
                "        goto done;",
                "    }",
                f"    err = {name}_bpf__attach({skel_var});",
                "    if (err) {",
                f"        fprintf(stderr, \"failed to attach skeleton {name}: %d\\n\", err);",
                "        goto done;",
                "    }",
            ]
        )
        if module_launch_latency_uprobe[idx]:
            module_attach_lines.extend(
                [
                    "    {",
                    "        const char *target_bin = getenv(\"PYE_TARGET_BINARY\");",
                    "        const char *target_bin_alt = getenv(\"PYE_TARGET_BINARY_ALT\");",
                    "        const char *target_bins[2] = { target_bin, target_bin_alt };",
                    "        const char *launch_sym = getenv(\"PYE_CUDA_LAUNCH_SYMBOL\");",
                    "        const char *launch_offsets = getenv(\"PYE_CUDA_LAUNCH_OFFSETS\");",
                    "        const char *candidate_syms[4] = {",
                    "            (launch_sym && launch_sym[0]) ? launch_sym : \"cudaLaunchKernel\",",
                    "            \"cudaLaunchKernel\",",
                    "            \"cudaLaunchKernel_ptsz\",",
                    "            \"__cudaLaunchKernel_ptsz\",",
                    "        };",
                    f"        struct bpf_link **candidate_links[6] = {{",
                    f"            &launch_uprobe_link_{idx}_0,",
                    f"            &launch_uprobe_link_{idx}_1,",
                    f"            &launch_uprobe_link_{idx}_2,",
                    f"            &launch_uprobe_link_{idx}_3,",
                    f"            &launch_uprobe_link_{idx}_4,",
                    f"            &launch_uprobe_link_{idx}_5,",
                    "        };",
                    "        int link_slot = 0;",
                    "        int attach_success = 0;",
                    f"        if (calibrate_launch_clock_offset({skel_var}->obj) != 0) {{",
                    f"            fprintf(stderr, \"failed to calibrate launch_latency clock offset for {name}\\n\");",
                    "            err = 1;",
                    "            goto done;",
                    "        }",
                    "        if ((!target_bin || !target_bin[0]) && (!target_bin_alt || !target_bin_alt[0])) {",
                    "            fprintf(stderr, \"missing PYE_TARGET_BINARY for launch_latency uprobe\\n\");",
                    "            err = 1;",
                    "            goto done;",
                    "        }",
                    "        for (int bi = 0; bi < 2; bi++) {",
                    "            const char *cur_target = target_bins[bi];",
                    "            if (!cur_target || !cur_target[0])",
                    "                continue;",
                    "            for (int si = 0; si < 4; si++) {",
                    "                bool duplicate = false;",
                    "                for (int sj = 0; sj < si; sj++) {",
                    "                    if (strcmp(candidate_syms[si], candidate_syms[sj]) == 0) {",
                    "                        duplicate = true;",
                    "                        break;",
                    "                    }",
                    "                }",
                    "                if (duplicate)",
                    "                    continue;",
                    "                LIBBPF_OPTS(bpf_uprobe_opts, launch_uopts,",
                    "                    .func_name = candidate_syms[si],",
                    "                    .retprobe = false,",
                    "                );",
                    "                struct bpf_link *tmp_link = bpf_program__attach_uprobe_opts(",
                    f"                    {skel_var}->progs.launch_latency_uprobe, -1, cur_target, 0, &launch_uopts);",
                    "                int attach_err = (int)libbpf_get_error(tmp_link);",
                    "                if (attach_err)",
                    "                    continue;",
                    "                if (link_slot < 6) {",
                    "                    *candidate_links[link_slot] = tmp_link;",
                    "                    link_slot++;",
                    "                }",
                    "                attach_success++;",
                    "            }",
                    "        }",
                    "        if (attach_success == 0 && launch_offsets && launch_offsets[0] && target_bin && target_bin[0]) {",
                    "            char offsets_buf[256];",
                    "            strncpy(offsets_buf, launch_offsets, sizeof(offsets_buf) - 1);",
                    "            offsets_buf[sizeof(offsets_buf) - 1] = '\\0';",
                    "            char *saveptr = NULL;",
                    "            for (char *tok = strtok_r(offsets_buf, \",\", &saveptr); tok; tok = strtok_r(NULL, \",\", &saveptr)) {",
                    "                unsigned long long off = strtoull(tok, NULL, 0);",
                    "                if (off == 0)",
                    "                    continue;",
                    "                LIBBPF_OPTS(bpf_uprobe_opts, launch_uopts,",
                    "                    .func_name = NULL,",
                    "                    .retprobe = false,",
                    "                );",
                    "                struct bpf_link *tmp_link = bpf_program__attach_uprobe_opts(",
                    f"                    {skel_var}->progs.launch_latency_uprobe, -1, target_bin, (size_t)off, &launch_uopts);",
                    "                int attach_err = (int)libbpf_get_error(tmp_link);",
                    "                if (attach_err)",
                    "                    continue;",
                    "                if (link_slot < 6) {",
                    "                    *candidate_links[link_slot] = tmp_link;",
                    "                    link_slot++;",
                    "                }",
                    "                attach_success++;",
                    "            }",
                    "        }",
                    "        if (attach_success == 0) {",
                    f"            fprintf(stderr, \"failed to attach launch_latency uprobe for {name} on configured targets\\n\");",
                    "            err = 1;",
                    "            goto done;",
                    "        }",
                    "    }",
                ]
            )

    for idx, name in reversed(list(enumerate(module_app_names))):
        skel_var = f"skel_{idx}"
        dump_c = "1" if module_dump_maps[idx] else "0"
        module_teardown_lines.extend(
            [
                f"    if (launch_uprobe_link_{idx}_5)",
                f"        bpf_link__destroy(launch_uprobe_link_{idx}_5);",
                f"    if (launch_uprobe_link_{idx}_4)",
                f"        bpf_link__destroy(launch_uprobe_link_{idx}_4);",
                f"    if (launch_uprobe_link_{idx}_3)",
                f"        bpf_link__destroy(launch_uprobe_link_{idx}_3);",
                f"    if (launch_uprobe_link_{idx}_2)",
                f"        bpf_link__destroy(launch_uprobe_link_{idx}_2);",
                f"    if (launch_uprobe_link_{idx}_1)",
                f"        bpf_link__destroy(launch_uprobe_link_{idx}_1);",
                f"    if (launch_uprobe_link_{idx}_0)",
                f"        bpf_link__destroy(launch_uprobe_link_{idx}_0);",
                f"    if ({skel_var} && {dump_c})",
                f"        dump_bpf_maps({skel_var}->obj);",
                f"    {name}_bpf__destroy({skel_var});",
            ]
        )

    decl_block = "\n".join(module_decl_lines)
    attach_block = "\n".join(module_attach_lines)
    teardown_block = "\n".join(module_teardown_lines)

    return f'''#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <errno.h>
#include <unistd.h>
#include <bpf/bpf.h>
#include <bpf/libbpf.h>
{includes}

static volatile bool g_exiting = false;

static bool is_all_zero(const unsigned char *buf, size_t sz)
{{
    for (size_t i = 0; i < sz; i++) {{
        if (buf[i] != 0)
            return false;
    }}
    return true;
}}

static void print_hex(const unsigned char *buf, size_t sz)
{{
    for (size_t i = 0; i < sz; i++)
        printf("%02x", buf[i]);
}}

static size_t min_size(size_t a, size_t b)
{{
    return a < b ? a : b;
}}

static int calibrate_launch_clock_offset(struct bpf_object *obj)
{{
    struct bpf_map *offset_map = NULL;
    int fd = -1;
    struct timespec ts_mono = {{0}};
    struct timespec ts_real = {{0}};
    __u32 key = 0;
    long long mono_ns = 0;
    long long real_ns = 0;
    long long offset_ns = 0;

    offset_map = bpf_object__find_map_by_name(obj, "pye_launch_clock_offset");
    if (!offset_map)
        return 0;

    fd = bpf_map__fd(offset_map);
    if (fd < 0) {{
        fprintf(stderr, "launch_latency: invalid offset map fd\\n");
        return -1;
    }}

    if (clock_gettime(CLOCK_MONOTONIC, &ts_mono) != 0) {{
        fprintf(stderr, "launch_latency: CLOCK_MONOTONIC failed: %s\\n", strerror(errno));
        return -1;
    }}

    if (clock_gettime(CLOCK_REALTIME, &ts_real) != 0) {{
        fprintf(stderr, "launch_latency: CLOCK_REALTIME failed: %s\\n", strerror(errno));
        return -1;
    }}

    mono_ns = (long long)ts_mono.tv_sec * 1000000000LL + (long long)ts_mono.tv_nsec;
    real_ns = (long long)ts_real.tv_sec * 1000000000LL + (long long)ts_real.tv_nsec;
    offset_ns = real_ns - mono_ns;

    if (bpf_map_update_elem(fd, &key, &offset_ns, BPF_ANY) != 0) {{
        fprintf(stderr, "launch_latency: failed to update offset map: %s\\n", strerror(errno));
        return -1;
    }}

    return 0;
}}

static void dump_bpf_maps(struct bpf_object *obj)
{{
    struct bpf_map *map = NULL;
    const __u32 max_dump_entries = 2000;

    bpf_object__for_each_map(map, obj) {{
        const char *name = bpf_map__name(map);
        int fd = bpf_map__fd(map);
        __u32 key_size = bpf_map__key_size(map);
        __u32 value_size = bpf_map__value_size(map);
        __u32 max_entries = bpf_map__max_entries(map);
        enum bpf_map_type type = bpf_map__type(map);

        if (!name || fd < 0)
            continue;

        if (strncmp(name, "pye_", 4) != 0)
            continue;

        if (strcmp(name, "pye_timing_start") == 0)
            continue;

        __u32 map_entry_cap = max_dump_entries;
        if (strcmp(name, "pye_smocc_bitmaps") == 0 || strcmp(name, "pye_smocc_blk_cnt") == 0)
            map_entry_cap = 8192;

        printf("PYE|mapmeta|%s|%u|%u|%u\\n", name, key_size, value_size, max_entries);

        if (type == BPF_MAP_TYPE_ARRAY || type == 1504) {{
            unsigned char *key_buf = calloc(1, key_size);
            unsigned char *value_buf = calloc(1, value_size);
            __u32 emitted = 0;
            if (!key_buf || !value_buf) {{
                free(key_buf);
                free(value_buf);
                continue;
            }}

            for (__u32 idx = 0; idx < max_entries; idx++) {{
                memset(key_buf, 0, key_size);
                memcpy(key_buf, &idx, min_size(sizeof(idx), key_size));
                if (bpf_map_lookup_elem(fd, key_buf, value_buf) != 0)
                    continue;
                if (is_all_zero(value_buf, value_size))
                    continue;

                if (emitted >= map_entry_cap) {{
                    printf("PYE|maptrunc|%s|%u\\n", name, emitted);
                    break;
                }}

                printf("PYE|map|%s|", name);
                print_hex(key_buf, key_size);
                printf("|");
                print_hex(value_buf, value_size);
                printf("\\n");
                emitted++;
            }}

            free(key_buf);
            free(value_buf);
            continue;
        }}

        if (type == BPF_MAP_TYPE_HASH) {{
            unsigned char *key_buf = calloc(1, key_size);
            unsigned char *next_key_buf = calloc(1, key_size);
            unsigned char *value_buf = calloc(1, value_size);
            __u32 emitted = 0;
            __u32 scanned = 0;
            if (!key_buf || !next_key_buf || !value_buf) {{
                free(key_buf);
                free(next_key_buf);
                free(value_buf);
                continue;
            }}

            void *prev_key = NULL;
            while (bpf_map_get_next_key(fd, prev_key, next_key_buf) == 0) {{
                scanned++;
                if (scanned >= map_entry_cap) {{
                    printf("PYE|maptrunc|%s|%u\\n", name, emitted);
                    break;
                }}
                if (bpf_map_lookup_elem(fd, next_key_buf, value_buf) == 0) {{
                    if (!is_all_zero(value_buf, value_size)) {{
                        if (emitted >= map_entry_cap) {{
                            printf("PYE|maptrunc|%s|%u\\n", name, emitted);
                            break;
                        }}
                        printf("PYE|map|%s|", name);
                        print_hex(next_key_buf, key_size);
                        printf("|");
                        print_hex(value_buf, value_size);
                        printf("\\n");
                        emitted++;
                    }}
                }}
                memcpy(key_buf, next_key_buf, key_size);
                prev_key = key_buf;
            }}

            free(key_buf);
            free(next_key_buf);
            free(value_buf);
        }}
    }}
}}

static void on_signal(int sig)
{{
    (void)sig;
    g_exiting = true;
}}

int main(void)
{{
    int err = 0;

{decl_block}

    setvbuf(stdout, NULL, _IOLBF, 0);
    setvbuf(stderr, NULL, _IOLBF, 0);
    libbpf_set_print(NULL);

    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);

{attach_block}

    printf("PYE|loader|ready\\n");
    while (!g_exiting) {{
        sleep(1);
    }}

done:
{teardown_block}
    return err ? 1 : 0;
}}
'''


def _build_generated_program(
    workspace: Path,
    controller_app_name: str,
    module_app_names: Sequence[str],
) -> None:
    logs: List[str] = []

    for module_name in module_app_names:
        skel_target = f".output/{module_name}.skel.h"
        cmd = ["make", "-C", str(workspace), skel_target]
        proc = subprocess.run(cmd, text=True, capture_output=True)
        logs.append(proc.stdout)
        logs.append(proc.stderr)
        if proc.returncode != 0:
            raise RuntimeErrorWithLogs("failed to build generated profiler", "\n".join(logs))

    cmd = ["make", "-C", str(workspace), f"APPS={controller_app_name}", controller_app_name]
    proc = subprocess.run(cmd, text=True, capture_output=True)
    logs.append(proc.stdout)
    logs.append(proc.stderr)
    if proc.returncode != 0:
        raise RuntimeErrorWithLogs("failed to build generated profiler", "\n".join(logs))


def _cleanup_generated_program(
    workspace: Path,
    controller_app_name: str,
    module_app_names: Sequence[str],
) -> None:
    app_names = [controller_app_name, *module_app_names]

    paths = [
        workspace / f"{controller_app_name}.c",
        workspace / controller_app_name,
    ]
    for name in app_names:
        paths.append(workspace / f"{name}.bpf.c")

    output_globs: List[str] = []
    for name in app_names:
        output_globs.extend(
            [
                f"{workspace}/.output/{name}.o",
                f"{workspace}/.output/{name}.bpf.o",
                f"{workspace}/.output/{name}.tmp.bpf.o",
                f"{workspace}/.output/{name}.skel.h",
            ]
        )

    for path in paths:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        except Exception:
            pass

    for pattern in output_globs:
        for match in glob.glob(pattern):
            try:
                Path(match).unlink()
            except Exception:
                pass


def _is_bpftime_noise(line: str) -> bool:
    lower = line.lower()
    if line.startswith("[ptxpass]"):
        return True
    if line.startswith("[") and "bpftime" in lower and ("[info]" in lower or "[warning]" in lower or "[debug]" in lower):
        return True
    return False


def _extract_pye_event_tag(line: str) -> Optional[str]:
    match = re.search(r"PYE\|([^|\n]+)\|", line)
    if not match:
        fallback = re.search(r"(?:^|\s)(timing|thread|exit|count|block|loader)\|", line)
        if not fallback:
            return None
        return fallback.group(1)
    return match.group(1)


def _profiler_map_names(profiler: Profiler, kernel_count: int) -> Set[str]:
    names: Set[str] = set()
    kernels = [f"__pye_kernel_{idx}" for idx in range(max(1, kernel_count))]
    source = render_combined_bpf_source([profiler], kernels)
    for line in source.splitlines():
        m = _MAP_DECL_RE.search(line)
        if m:
            names.add(m.group(1))
    return names


def _emit_verbose_map_dump(log_text: str, allowed_map_names: Set[str]) -> None:
    if not allowed_map_names:
        return

    printed_header = False
    for raw_line in log_text.splitlines():
        if not raw_line.startswith("PYE|"):
            continue

        parts = raw_line.split("|", 3)
        if len(parts) < 3:
            continue

        tag = parts[1]
        if tag not in {"map", "mapmeta", "maptrunc"}:
            continue

        map_name = parts[2]
        if map_name not in allowed_map_names:
            continue

        if not printed_header:
            print("[pyegpu] verbose map dump follows")
            printed_header = True
        print(raw_line)


def _tee_pipe(
    pipe,
    stream,
    sink: List[str],
    filter_noise: bool = False,
    emit_to_stream: bool = True,
    verbose_event_tags: Optional[Set[str]] = None,
) -> None:
    active_verbose_tags = verbose_event_tags or set()
    try:
        for line in iter(pipe.readline, ""):
            sink.append(line)
            if not emit_to_stream:
                continue
            if filter_noise and _is_bpftime_noise(line):
                continue

            tag = _extract_pye_event_tag(line)
            if tag is not None:
                if tag == "loader":
                    continue
                if tag not in active_verbose_tags:
                    continue

            print(line, end="", file=stream, flush=True)
    except UnicodeDecodeError:
        # Binary data from concurrent GPU bpf_printk can corrupt the stream.
        # Switch to raw byte reading for the remainder.
        raw_pipe = pipe.buffer if hasattr(pipe, "buffer") else pipe
        try:
            while True:
                chunk = raw_pipe.read(4096)
                if not chunk:
                    break
                text = chunk.decode("utf-8", errors="replace")
                for line in text.splitlines(keepends=True):
                    sink.append(line)
        except Exception:
            pass
    finally:
        try:
            pipe.close()
        except Exception:
            pass


def run_profile_once(
    profilers: Sequence[Profiler],
    kernels: List[str],
    command: Sequence[str],
    config: RuntimeConfig,
    duration: Optional[float],
) -> Dict:
    if not profilers:
        raise RuntimeError("no profilers selected")

    has_end_of_run_map_profiler = any(
        p.output_kind() == ProfilerOutputKind.END_OF_RUN_MAP for p in profilers
    )

    phase_timings_sec: Dict[str, float] = {
        "generate_ebpf_programs": 0.0,
        "build_programs": 0.0,
        "start_runtime": 0.0,
        "application_runtime": 0.0,
        "map_dump": 0.0,
        "map_parse": 0.0,
    }

    verbose_event_tags: Set[str] = set()
    kernel_count = max(1, len(kernels))
    verbose_map_names: Set[str] = set()
    for p in profilers:
        if getattr(p, "verbose", False) and p.output_kind() == ProfilerOutputKind.STREAM_EVENTS:
            tag = p.event_tag()
            if tag:
                verbose_event_tags.add(tag)
        if (
            getattr(p, "verbose", False)
            and p.output_kind() == ProfilerOutputKind.END_OF_RUN_MAP
            and p.allow_verbose_map_dump()
        ):
            verbose_map_names.update(_profiler_map_names(p, kernel_count))

    server_so = config.bpftime_root / "build/runtime/syscall-server/libbpftime-syscall-server.so"
    agent_so = config.bpftime_root / "build/runtime/agent/libbpftime-agent.so"
    _ensure_exists(config.bpftime_root, "bpftime root")
    _ensure_exists(server_so, "syscall server shared library")
    _ensure_exists(agent_so, "agent shared library")

    session_id = uuid.uuid4().hex[:12]
    shm_name = f"bpftime_maps_shm_pyegpu_{session_id}"
    controller_app_name = f"pyegpu_{session_id}"

    module_specs: List[Dict] = []
    if len(profilers) == 1:
        profiler = profilers[0]
        module_specs.append(
            {
                "name": f"{controller_app_name}_0_{_sanitize_identifier(profiler.name)}",
                "profilers": [profiler],
                "dump_maps": profiler.output_kind() == ProfilerOutputKind.END_OF_RUN_MAP,
                "namespace_profiler": profiler,
            }
        )
    else:
        # Current bpftime runtime path is more reliable with one merged module
        # than with multiple simultaneously attached skeleton objects.
        module_specs.append(
            {
                "name": f"{controller_app_name}_combined",
                "profilers": list(profilers),
                "dump_maps": has_end_of_run_map_profiler,
                "namespace_profiler": None,
            }
        )

    module_app_names: List[str] = [spec["name"] for spec in module_specs]
    module_dump_maps: List[bool] = [spec["dump_maps"] for spec in module_specs]
    module_launch_latency_uprobe: List[bool] = [
        any(p.name == "launch_latency" for p in spec["profilers"])
        for spec in module_specs
    ]

    workspace, run_root = _prepare_run_workspace(config.bpftime_root, session_id)

    gen_start = time.perf_counter()
    for spec in module_specs:
        module_name = spec["name"]
        module_bpf_source = _render_bpf_source(spec["profilers"], kernels)
        namespace_profiler = spec["namespace_profiler"]
        if namespace_profiler is not None:
            module_bpf_source = _namespace_module_bpf_source(
                namespace_profiler,
                kernel_count,
                module_bpf_source,
                module_name,
            )
        module_bpf_path = workspace / f"{module_name}.bpf.c"
        module_bpf_path.write_text(module_bpf_source)

    controller_bpf_source = _render_controller_bpf_source()
    loader_source = _render_loader_source(
        module_app_names,
        module_dump_maps,
        module_launch_latency_uprobe,
    )
    controller_bpf_path = workspace / f"{controller_app_name}.bpf.c"
    loader_path = workspace / f"{controller_app_name}.c"
    server_bin = workspace / controller_app_name

    controller_bpf_path.write_text(controller_bpf_source)
    loader_path.write_text(loader_source)
    phase_timings_sec["generate_ebpf_programs"] = time.perf_counter() - gen_start
    # print(
    #     "[pyegpu] phase generate_ebpf_programs completed in "
    #     f"{phase_timings_sec['generate_ebpf_programs']:.6f} sec"
    # )

    try:
        print("[pyegpu] building generated profiler")
        build_start = time.perf_counter()
        _build_generated_program(workspace, controller_app_name, module_app_names)
        phase_timings_sec["build_programs"] = time.perf_counter() - build_start
        # print(
        #     "[pyegpu] phase build_programs completed in "
        #     f"{phase_timings_sec['build_programs']:.6f} sec"
        # )

        if config.dry_run:
            print("[pyegpu] dry-run enabled; skipping runtime startup and application launch")
            return {
                "session_id": session_id,
                "command": list(command),
                "app_pid": None,
                "timed_out": False,
                "app_return_code": None,
                "server_return_code": None,
                "shared_memory_name": shm_name,
                "profiler_names": [p.name for p in profilers],
                "phase_timings_sec": phase_timings_sec,
                "results": {},
                "dry_run": True,
                "artifacts": {
                    "workspace": str(workspace),
                    "run_root": str(run_root),
                    "controller": controller_app_name,
                    "modules": list(module_app_names),
                },
            }

        env_common = os.environ.copy()
        env_common["BPFTIME_GLOBAL_SHM_NAME"] = shm_name
        env_common.setdefault("BPFTIME_LOG_OUTPUT", "/dev/null")
        env_common.setdefault("SPDLOG_LEVEL", "off")
        env_common.setdefault("BPFTIME_LOG_LEVEL", "OFF")

        server_env = env_common.copy()
        server_env["LD_PRELOAD"] = str(server_so)
        if command:
            command0 = str(command[0])
            if os.path.isabs(command0) or "/" in command0:
                target_binary = str(Path(command0).resolve())
            else:
                target_binary = shutil.which(command0) or command0
            launch_target_binary = target_binary
            launch_target_binary_alt = ""
            launch_symbol = "cudaLaunchKernel"
            launch_offsets: List[int] = []
            if any(p.name == "launch_latency" for p in profilers):
                detected_symbol = _resolve_cuda_launch_symbol(target_binary)
                if detected_symbol:
                    launch_symbol = detected_symbol
                launch_offsets = _resolve_cuda_launch_offsets(target_binary)
                cudart_binary = _resolve_linked_libcudart(target_binary)
                if cudart_binary:
                    launch_target_binary_alt = cudart_binary
            server_env["PYE_TARGET_BINARY"] = launch_target_binary
            if launch_target_binary_alt:
                server_env["PYE_TARGET_BINARY_ALT"] = launch_target_binary_alt
            if launch_offsets:
                server_env["PYE_CUDA_LAUNCH_OFFSETS"] = ",".join(hex(v) for v in launch_offsets)
            server_env.setdefault("PYE_CUDA_LAUNCH_SYMBOL", launch_symbol)

        app_env = env_common.copy()
        app_env["LD_PRELOAD"] = str(agent_so)
        if config.app_env_overrides:
            app_env.update(config.app_env_overrides)

        print("[pyegpu] starting bpftime runtime")
        runtime_start = time.perf_counter()
        server_proc = subprocess.Popen(
            [str(server_bin)],
            env=server_env,
            cwd=str(workspace),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            preexec_fn=os.setsid,
        )

        try:
            ready_deadline = time.time() + config.startup_timeout_sec
            shm_path = Path("/dev/shm") / shm_name
            while time.time() < ready_deadline:
                if server_proc.poll() is not None:
                    out, err = server_proc.communicate(timeout=1)
                    raise RuntimeErrorWithLogs(
                        "server exited before startup",
                        (out or "") + "\n" + (err or ""),
                    )
                if shm_path.exists():
                    break
                time.sleep(0.05)
            else:
                raise RuntimeErrorWithLogs("timeout waiting for server shared memory")

            time.sleep(config.startup_grace_sec)
            phase_timings_sec["start_runtime"] = time.perf_counter() - runtime_start
            # print(
            #     "[pyegpu] phase start_runtime completed in "
            #     f"{phase_timings_sec['start_runtime']:.6f} sec"
            # )

            print("[pyegpu] launching application")
            app_proc = subprocess.Popen(
                list(command),
                env=app_env,
                cwd=os.getcwd(),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                preexec_fn=os.setsid,
            )
            print(f"[pyegpu] application PID {app_proc.pid}")
            if config.app_started_callback is not None:
                config.app_started_callback(app_proc.pid)

            app_stdout_lines: List[str] = []
            app_stderr_lines: List[str] = []
            t_out = threading.Thread(
                target=_tee_pipe,
                args=(app_proc.stdout, sys.stdout, app_stdout_lines, True, True, verbose_event_tags),
                daemon=True,
            )
            t_err = threading.Thread(
                target=_tee_pipe,
                args=(app_proc.stderr, sys.stderr, app_stderr_lines, True, True, verbose_event_tags),
                daemon=True,
            )
            t_out.start()
            t_err.start()

            timed_out = False
            app_runtime_start = time.perf_counter()
            try:
                app_rc = app_proc.wait(timeout=duration) if duration else app_proc.wait()
            except subprocess.TimeoutExpired:
                timed_out = True
                os.killpg(os.getpgid(app_proc.pid), signal.SIGTERM)
                app_rc = app_proc.wait(timeout=5)
            phase_timings_sec["application_runtime"] = time.perf_counter() - app_runtime_start
            # print(
            #     "[pyegpu] phase application_runtime completed in "
            #     f"{phase_timings_sec['application_runtime']:.6f} sec"
            # )

            t_out.join(timeout=2)
            t_err.join(timeout=2)

            if has_end_of_run_map_profiler:
                print("[pyegpu] application is complete; bpftime runtime is dumping maps")
                map_dump_start = time.perf_counter()
            os.killpg(os.getpgid(server_proc.pid), signal.SIGINT)
            try:
                server_out, server_err = server_proc.communicate(
                    timeout=config.server_shutdown_timeout_sec
                )
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(server_proc.pid), signal.SIGKILL)
                server_out, server_err = server_proc.communicate(timeout=2)
            if has_end_of_run_map_profiler:
                phase_timings_sec["map_dump"] = time.perf_counter() - map_dump_start
                # print(
                #     "[pyegpu] phase map_dump completed in "
                #     f"{phase_timings_sec['map_dump']:.6f} sec"
                # )
            else:
                print("[pyegpu] phase map_dump skipped (stream_events-only profilers)")

            app_out = "".join(app_stdout_lines)
            app_err = "".join(app_stderr_lines)
            log_text = (server_out or "") + "\n" + (server_err or "") + "\n" + app_out + "\n" + app_err
            if has_end_of_run_map_profiler:
                _emit_verbose_map_dump((server_out or "") + "\n" + (server_err or ""), verbose_map_names)
            print("[pyegpu] run is complete and the data is being parsed")
            map_parse_start = time.perf_counter()
            results = {
                p.name: p.parse_server_log(log_text, kernels)
                for p in profilers
            }
            for p in profilers:
                if not getattr(p, "verbose", False):
                    continue
                verbose_lines = p.format_verbose_output(results.get(p.name, {}))
                if not verbose_lines:
                    continue
                print(f"[pyegpu] verbose output for {p.name}")
                for line in verbose_lines:
                    print(line)
            phase_timings_sec["map_parse"] = time.perf_counter() - map_parse_start
            # print(
            #     "[pyegpu] phase map_parse completed in "
            #     f"{phase_timings_sec['map_parse']:.6f} sec"
            # )

            return {
                "session_id": session_id,
                "command": list(command),
                "app_pid": app_proc.pid,
                "timed_out": timed_out,
                "app_return_code": app_rc,
                "server_return_code": server_proc.returncode,
                "shared_memory_name": shm_name,
                "profiler_names": [p.name for p in profilers],
                "phase_timings_sec": phase_timings_sec,
                "results": results,
            }
        finally:
            if server_proc.poll() is None:
                try:
                    os.killpg(os.getpgid(server_proc.pid), signal.SIGKILL)
                except Exception:
                    pass
            _cleanup_shm(shm_name)
    finally:
        if not config.preserve_artifacts:
            _cleanup_generated_program(workspace, controller_app_name, module_app_names)
            _cleanup_run_workspace(run_root)
        else:
            print(f"[pyegpu] preserving generated artifacts in {run_root}")
