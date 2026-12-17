"""Hardware/software spec & resource profiler (execution time, CPU%, RAM).

Measurement methodology and units:
  - Wall-clock execution time: ``time.perf_counter()`` in seconds (and ms).
  - Process CPU utilization (%): ``((d_user + d_system) / wall_s) * 100.0``
    via ``psutil.Process.cpu_times()`` (100% = 1 full logical core; may exceed
    100% under multi-threaded LightGBM/PyTorch execution).
  - System-normalized CPU utilization (%): ``cpu_percent_process / logical_cpus``
    bounded in [0, 100]% of total host CPU capacity.
  - Memory usage (MB): Peak process RSS (``memory_info().rss / (1024**2)``)
    sampled in a background thread every 20 ms during execution, alongside
    start RSS, end RSS, RSS delta, and ``tracemalloc`` Python peak allocation.
"""
from __future__ import annotations

import os
import platform
import sys
import threading
import time
import tracemalloc
from dataclasses import asdict, dataclass
from typing import Any, Callable, TypeVar

import psutil

T = TypeVar("T")


def collect_environment_specs() -> dict[str, Any]:
    """Capture actual hardware and software versions for experiment reproducibility."""
    specs: dict[str, Any] = {
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": sys.version.split()[0],
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        "ram_available_gb": round(psutil.virtual_memory().available / (1024 ** 3), 2),
    }
    for mod_name in ("numpy", "pandas", "sklearn", "lightgbm", "torch", "transformers", "sentence_transformers"):
        try:
            mod = __import__(mod_name)
            specs[f"{mod_name}_version"] = getattr(mod, "__version__", "unknown")
        except ImportError:
            specs[f"{mod_name}_version"] = "not_installed"
    try:
        import torch

        specs["cuda_available"] = bool(torch.cuda.is_available())
        specs["device"] = "cuda" if torch.cuda.is_available() else "cpu"
        if torch.cuda.is_available():
            specs["cuda_device_name"] = torch.cuda.get_device_name(0)
    except Exception:
        specs["cuda_available"] = False
        specs["device"] = "cpu"
    return specs


@dataclass
class ResourceProfile:
    execution_time_s: float
    execution_time_ms: float
    cpu_time_user_s: float
    cpu_time_system_s: float
    cpu_percent_process: float
    cpu_percent_system: float
    rss_start_mb: float
    rss_end_mb: float
    rss_peak_mb: float
    rss_delta_mb: float
    python_heap_peak_mb: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def profile_callable(
    fn: Callable[..., T],
    *args: Any,
    sample_interval_s: float = 0.02,
    min_sample_window_s: float = 0.0,
    **kwargs: Any,
) -> tuple[T, ResourceProfile]:
    """Execute ``fn(*args, **kwargs)`` while measuring wall time, CPU%, and RAM.

    When ``min_sample_window_s`` > 0 and a single call finishes faster than an OS
    scheduler tick (~15 ms on Windows), repeats ``fn`` until ``min_sample_window_s``
    elapses so CPU utilization is genuinely measured while still reporting the
    single-call wall latency.
    """
    proc = psutil.Process(os.getpid())
    logical_cpus = max(psutil.cpu_count(logical=True) or 1, 1)
    mb = 1024.0 * 1024.0

    rss_start = proc.memory_info().rss / mb
    peak_rss = [rss_start]
    stop_event = threading.Event()

    def _sampler() -> None:
        while not stop_event.is_set():
            try:
                cur = proc.memory_info().rss / mb
                if cur > peak_rss[0]:
                    peak_rss[0] = cur
            except Exception:
                break
            stop_event.wait(sample_interval_s)

    sampler = threading.Thread(target=_sampler, daemon=True)
    tracemalloc_started_here = not tracemalloc.is_tracing()
    if tracemalloc_started_here:
        tracemalloc.start()
    else:
        tracemalloc.reset_peak()

    cpu_before = proc.cpu_times()
    t0 = time.perf_counter()
    first_wall_s = 1e-9
    sampler.start()
    try:
        result = fn(*args, **kwargs)
        first_wall_s = max(time.perf_counter() - t0, 1e-9)
        if min_sample_window_s > 0.0 and first_wall_s < min_sample_window_s:
            iters = 1
            while (time.perf_counter() - t0) < min_sample_window_s and iters < 200:
                fn(*args, **kwargs)
                iters += 1
    finally:
        total_wall_s = max(time.perf_counter() - t0, 1e-9)
        stop_event.set()
        sampler.join(timeout=0.5)
        cpu_after = proc.cpu_times()
        _, py_peak = tracemalloc.get_traced_memory()
        if tracemalloc_started_here:
            tracemalloc.stop()

    rss_end = proc.memory_info().rss / mb
    rss_peak = max(peak_rss[0], rss_start, rss_end)
    d_user = max(0.0, float(cpu_after.user - cpu_before.user))
    d_sys = max(0.0, float(cpu_after.system - cpu_before.system))
    cpu_proc_pct = ((d_user + d_sys) / total_wall_s) * 100.0
    cpu_sys_pct = min(100.0, cpu_proc_pct / logical_cpus)

    profile = ResourceProfile(
        execution_time_s=round(first_wall_s, 6),
        execution_time_ms=round(first_wall_s * 1000.0, 3),
        cpu_time_user_s=round(d_user, 6),
        cpu_time_system_s=round(d_sys, 6),
        cpu_percent_process=round(cpu_proc_pct, 2),
        cpu_percent_system=round(cpu_sys_pct, 2),
        rss_start_mb=round(rss_start, 2),
        rss_end_mb=round(rss_end, 2),
        rss_peak_mb=round(rss_peak, 2),
        rss_delta_mb=round(rss_peak - rss_start, 2),
        python_heap_peak_mb=round(py_peak / mb, 2),
    )
    return result, profile
