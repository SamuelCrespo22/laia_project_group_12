"""measure() records peak memory and duration, on CPU and on CUDA."""

import os
import sys
from types import SimpleNamespace

from src.models.evaluation import measure


def test_cpu_measures_rss_and_time():
    with measure("cpu") as stats:
        assert stats["rss_peak_bytes"] > 0

    assert stats["gpu_peak_bytes"] is None
    assert stats["seconds"] >= 0


def test_cuda_counts_only_this_process(monkeypatch):
    calls = []
    pid = os.getpid()
    processes = [
        SimpleNamespace(pid=pid, usedGpuMemory=300),
        SimpleNamespace(pid=pid + 1, usedGpuMemory=5000),
    ]
    fake = SimpleNamespace(
        nvmlInit=lambda: calls.append("init"),
        nvmlShutdown=lambda: calls.append("shutdown"),
        nvmlDeviceGetCount=lambda: 2,
        nvmlDeviceGetHandleByIndex=lambda index: index,
        nvmlDeviceGetComputeRunningProcesses=lambda handle: processes,
    )
    monkeypatch.setitem(sys.modules, "pynvml", fake)

    with measure("cuda") as stats:
        pass

    assert stats["gpu_peak_bytes"] == 600
    assert calls == ["init", "shutdown"]
