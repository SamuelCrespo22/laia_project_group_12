"""Atomic daily feature cache keyed by the model, semantics and source snapshot."""

import os
import tempfile
import zipfile
from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock

import numpy as np
from filelock import FileLock


@dataclass(frozen=True)
class DayFeatures:
    matrix: np.ndarray
    records: np.ndarray

    @property
    def nbytes(self):
        return self.matrix.nbytes + self.records.nbytes


class DailyCache:
    def __init__(self, path, max_bytes, *, lock_timeout=300):
        if max_bytes < 0:
            raise ValueError("Cache memory budget must be nonnegative")
        self.path = path
        self.path.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes
        self.lock_timeout = lock_timeout
        self._memory = OrderedDict()
        self._lock = Lock()
        self._bytes = 0

    def _remember(self, day, key, value):
        with self._lock:
            if day in self._memory:
                self._bytes -= self._memory.pop(day)[1].nbytes
            if value.nbytes <= self.max_bytes:
                self._memory[day] = (key, value)
                self._bytes += value.nbytes
                while self._bytes > self.max_bytes:
                    self._bytes -= self._memory.popitem(last=False)[1][1].nbytes

    def get(self, day, key, build):
        with self._lock:
            existing = self._memory.get(day)
            if existing and existing[0] == key:
                self._memory.move_to_end(day)
                return existing[1], "memory"
        path = self.path / f"{day}.npz"
        with FileLock(str(path.with_suffix(".lock")), timeout=self.lock_timeout):
            try:
                with np.load(path, allow_pickle=False) as stored:
                    if stored["key"].item() == key:
                        value = DayFeatures(stored["matrix"], stored["records"])
                        if value.matrix.ndim == 2 and len(value.matrix) == len(
                            value.records
                        ):
                            self._remember(day, key, value)
                            return value, "disk"
            except (OSError, EOFError, ValueError, KeyError, zipfile.BadZipFile):
                pass
            value = build()
            with tempfile.NamedTemporaryFile(
                dir=self.path, suffix=".pending", delete=False
            ) as out:
                staging = out.name
                try:
                    np.savez(out, key=key, matrix=value.matrix, records=value.records)
                    out.close()
                    os.replace(staging, path)
                finally:
                    out.close()
                    if os.path.exists(staging):
                        os.unlink(staging)
            self._remember(day, key, value)
            return value, "built"
