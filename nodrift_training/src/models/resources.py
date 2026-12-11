"""Process resource measurements shared by experiments."""

from contextlib import contextmanager
from threading import Event, Thread
from time import perf_counter

import psutil


@contextmanager
def measure(device):
    """Sample process RSS and, on CUDA, this process's allocated GPU memory."""
    process = psutil.Process()
    stop = Event()
    stats = {"rss_peak_bytes": 0, "gpu_peak_bytes": None}
    if device == "cuda":
        import pynvml

        pynvml.nvmlInit()
        handles = [
            pynvml.nvmlDeviceGetHandleByIndex(i)
            for i in range(pynvml.nvmlDeviceGetCount())
        ]

    def sample():
        stats["rss_peak_bytes"] = max(stats["rss_peak_bytes"], process.memory_info().rss)
        if device == "cuda":
            used = sum(
                p.usedGpuMemory
                for handle in handles
                for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
                if p.pid == process.pid
            )
            stats["gpu_peak_bytes"] = max(stats["gpu_peak_bytes"] or 0, used)

    def monitor():
        while not stop.wait(0.05):
            sample()

    sample()
    thread = Thread(target=monitor, daemon=True)
    thread.start()
    start = perf_counter()
    try:
        yield stats
    finally:
        stats["seconds"] = perf_counter() - start
        stop.set()
        thread.join()
        sample()
        if device == "cuda":
            pynvml.nvmlShutdown()
