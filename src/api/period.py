"""Retrospective prediction orchestration for the separately versioned No-Drift path."""

import hashlib
import json
import logging
import warnings
import zipfile
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import requests
from filelock import Timeout
from sklearn.exceptions import InconsistentVersionWarning

from scripts.ingest_bts import archive_lock, ensure_month, load_config, sha256
from src.api.day_cache import DailyCache, DayFeatures
from src.api.inference import BatchResult, parse_instance
from src.data.preprocessor import CLASSES, DEFAULT_CONFIG_PATH
from src.features.replay import FrozenTransform, NoServiceRows, Replay
from src.features.temporal_audit import (
    FEATURE_SEMANTICS,
    month_end,
    visible_aircraft_history,
    visible_operation_interval,
)

LOGGER = logging.getLogger(__name__)
TIME_POLICY = "service-month-end-v1"


def verify_bundle(bundle, digest):
    manifest_path = bundle / "manifest.json"
    if sha256(manifest_path) != digest:
        raise ValueError("Bundle manifest digest differs")
    manifest = json.loads(manifest_path.read_bytes())
    for name, expected in manifest["files"].items():
        path = (bundle / name).resolve()
        if not path.is_relative_to(bundle.resolve()) or sha256(path) != expected:
            raise ValueError(f"Bundle artifact digest differs: {name}")
    if (
        manifest["refit"] != "tr_v_t"
        or manifest["class_order"] != list(CLASSES)
        or len(manifest["features"]) != 217
        or len(set(manifest["features"])) != 217
    ):
        raise ValueError("Unexpected baseline package")
    return manifest


class CoverageError(Exception):
    def __init__(self, month, reason):
        self.month, self.reason = str(month), reason
        super().__init__(f"{self.month}: {self.reason}")


class PeriodPredictor:
    def __init__(
        self, model_root, archive, cache, max_bytes, *, lock_timeout=300, threads=2
    ):
        pointer = json.loads((model_root / "current.json").read_bytes())
        self.bundle = (model_root / pointer["directory"]).resolve()
        if not self.bundle.is_relative_to(model_root.resolve()):
            raise ValueError("Invalid baseline bundle location")
        self.digest = pointer["bundle_sha256"]
        manifest = verify_bundle(self.bundle, self.digest)
        self.version = str(pointer["version"])
        code = Path(__file__).resolve().parents[1]
        self.feature_code = hashlib.sha256(
            "".join(
                sha256(path)
                for path in sorted(
                    [
                        *code.joinpath("features").glob("*.py"),
                        code / "data/preprocessor.py",
                        code / "data/contract.py",
                        code / "models/transformers.py",
                        Path(__file__),
                    ]
                )
            ).encode()
        ).hexdigest()
        self.start = pd.Timestamp(manifest["rate_freeze_at"]).date()
        self.archive = archive
        self.cache = DailyCache(cache, max_bytes, lock_timeout=lock_timeout)
        self.lock_timeout = lock_timeout
        self.ingestion, _ = load_config(DEFAULT_CONFIG_PATH)
        self.transform = FrozenTransform.from_package(self.bundle)
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            self.model = joblib.load(self.bundle / "model.joblib")
        self.model.named_steps["model"].set_params(device="cpu", n_jobs=threads)
        if list(self.model.classes_) != [0, 1, 2]:
            raise ValueError("Unexpected baseline class order")

    def _build(self, paths, day):
        replay = Replay.from_package(paths, self.bundle, future_block_end=month_end)
        frame, positions = replay.day(
            day,
            aircraft_builder=visible_aircraft_history,
            interval_builder=visible_operation_interval,
        )
        values = {
            "position": positions.astype(np.int64),
            "prediction_at": frame.prediction_at.dt.as_unit("ns")
            .astype("int64")
            .to_numpy(),
            "origin": frame.ORIGIN.fillna("").to_numpy(dtype=str),
            "destination": frame.DEST.fillna("").to_numpy(dtype=str),
            "carrier": frame.OP_UNIQUE_CARRIER.fillna("").to_numpy(dtype=str),
            "flight_number": frame.OP_CARRIER_FL_NUM.astype("string")
            .fillna("")
            .to_numpy(dtype=str),
            "scheduled_departure": frame.CRS_DEP_TIME.fillna(-1).to_numpy(
                dtype=np.int64
            ),
        }
        records = np.rec.fromarrays(list(values.values()), names=list(values))
        return DayFeatures(self.transform.matrix(frame), records)

    def daily(self, day):
        month = day.to_period("M")
        paths = []
        hashes = {}
        # Locks writers and consumers to the same snapshot until materialization finishes.
        with (
            archive_lock(self.archive, self.lock_timeout),
            requests.Session() as session,
        ):
            for needed in (month - 1, month):
                try:
                    path, digest = ensure_month(
                        session,
                        self.archive,
                        self.ingestion,
                        needed.year,
                        needed.month,
                        validate_existing=False,
                    )
                except FileNotFoundError as error:
                    raise CoverageError(needed, "upstream_unavailable") from error
                except (
                    requests.RequestException,
                    OSError,
                    ValueError,
                    pa.ArrowException,
                    zipfile.BadZipFile,
                ) as error:
                    LOGGER.exception(
                        "BTS partition could not be prepared for %s", needed
                    )
                    raise CoverageError(
                        needed, "partition_preparation_failed"
                    ) from error
                paths.append(str(path))
                hashes[str(needed)] = digest
            fingerprint = json.dumps(
                {
                    "model_version": self.version,
                    "bundle": self.digest,
                    "features": FEATURE_SEMANTICS,
                    "code": self.feature_code,
                    "policy": TIME_POLICY,
                    "data": hashes,
                },
                sort_keys=True,
            ).encode()
            key = hashlib.sha256(fingerprint).hexdigest()
            data, cache = self.cache.get(
                day.date().isoformat(), key, lambda: self._build(paths, day)
            )
        return data, cache, hashes

    def classify(self, instances, fallback):
        result = BatchResult(
            classifications=[fallback] * len(instances),
            fallback=len(instances),
            class_order=list(CLASSES),
            probabilities=[None] * len(instances),
        )
        by_day = defaultdict(list)
        for position, instance in enumerate(instances):
            record, discarded = parse_instance(instance)
            result.discarded_fields.update(discarded)
            if record is not None and record.FL_DATE >= self.start:
                by_day[record.FL_DATE].append((position, record))

        for day, requests_for_day in by_day.items():
            try:
                data, _, _ = self.daily(pd.Timestamp(day))
            except (CoverageError, NoServiceRows, Timeout, OSError, pa.ArrowException):
                LOGGER.warning(
                    "No-Drift /classify history unavailable for %s", day, exc_info=True
                )
                continue
            rows = defaultdict(list)
            for index, row in enumerate(data.records):
                key = (
                    row["carrier"],
                    row["origin"],
                    row["destination"],
                    row["scheduled_departure"],
                )
                rows[key].append(index)
            matches = {}
            for position, record in requests_for_day:
                key = (
                    record.OP_UNIQUE_CARRIER,
                    record.ORIGIN,
                    record.DEST,
                    record.CRS_DEP_TIME,
                )
                candidates = rows.get(key, ())
                if record.OP_CARRIER_FL_NUM is not None:
                    candidates = [
                        i
                        for i in candidates
                        if data.records["flight_number"][i]
                        == str(record.OP_CARRIER_FL_NUM)
                    ]
                if (
                    len(candidates) == 1
                    and data.records["prediction_at"][candidates[0]]
                    != np.iinfo(np.int64).min
                ):
                    matches[position] = candidates[0]
            if matches:
                unique = list(dict.fromkeys(matches.values()))
                try:
                    classified = dict(
                        zip(unique, self.model.predict_proba(data.matrix[unique]))
                    )
                except Exception:
                    LOGGER.exception("No-Drift /classify inference failed for %s", day)
                    continue
                for position, index in matches.items():
                    scores = classified[index]
                    result.classifications[position] = CLASSES[scores.argmax()]
                    result.probabilities[position] = scores.tolist()
                result.fallback -= len(matches)
        return result

    def predict(self, request):
        result = {
            "model_version": self.version,
            "feature_semantics": FEATURE_SEMANTICS,
            "history_policy": TIME_POLICY,
            "coverage": [],
            "predictions": [],
        }
        unavailable = {}
        for day in pd.date_range(request.start_date, request.end_date):
            stamp = day.date().isoformat()
            month = day.to_period("M")
            failure = next(
                (
                    unavailable[str(m)]
                    for m in (month - 1, month)
                    if str(m) in unavailable
                ),
                None,
            )
            try:
                if failure:
                    raise failure
                data, cache, hashes = self.daily(day)
            except CoverageError as error:
                unavailable[error.month] = error
                result["coverage"].append(
                    {
                        "service_date": stamp,
                        "status": "unavailable",
                        "required_month": error.month,
                        "reason": error.reason,
                    }
                )
                continue
            except Timeout:
                result["coverage"].append(
                    {
                        "service_date": stamp,
                        "status": "unavailable",
                        "reason": "archive_or_cache_busy",
                    }
                )
                continue
            except NoServiceRows:
                result["coverage"].append(
                    {
                        "service_date": stamp,
                        "status": "unavailable",
                        "required_month": str(month),
                        "reason": "service_day_missing",
                    }
                )
                continue
            except (OSError, pa.ArrowException):
                LOGGER.exception("No-Drift archive or feature cache read/write failed")
                result["coverage"].append(
                    {
                        "service_date": stamp,
                        "status": "unavailable",
                        "reason": "partition_preparation_failed",
                    }
                )
                continue
            result["coverage"].append(
                {
                    "service_date": stamp,
                    "status": "available",
                    "cache": cache,
                    "partitions": hashes,
                }
            )
            selected = np.ones(len(data.records), dtype=bool)
            for field in ("carrier", "origin", "destination"):
                value = getattr(request, field)
                if value:
                    selected &= data.records[field] == value
            valid = data.records["prediction_at"] != np.iinfo(np.int64).min
            score = (
                self.model.predict_proba(data.matrix[selected & valid])
                if (selected & valid).any()
                else []
            )
            probabilities = iter(score)
            for record in data.records[selected]:
                row = {field: record[field].item() for field in record.dtype.names}
                row.pop("scheduled_departure")
                timestamp = row.pop("prediction_at")
                if timestamp == np.iinfo(np.int64).min:
                    row.update(
                        prediction_at=None,
                        prediction=None,
                        probabilities=None,
                        reason="prediction_clock_missing",
                    )
                else:
                    values = next(probabilities)
                    row.update(
                        prediction_at=pd.Timestamp(timestamp, tz="UTC").isoformat(),
                        prediction=CLASSES[int(values.argmax())],
                        probabilities=dict(zip(CLASSES, values.tolist())),
                    )
                result["predictions"].append({"service_date": stamp, **row})
        missing = [row for row in result["coverage"] if row["status"] == "unavailable"]
        result["status"] = "partial" if missing else "complete"
        if missing and (
            not request.allow_partial or len(missing) == len(result["coverage"])
        ):
            result["status"] = "unavailable"
            result["predictions"] = []
        return result
