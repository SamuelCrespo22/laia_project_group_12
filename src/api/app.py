import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import yaml
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.api.inference import classify
from src.api.schemas import (
    LabelsDelivery,
    LabelsReceipt,
    PeriodRequest,
    PredictionRequest,
    PredictionResponse,
)
from src.data.preprocessor import CLASSES, DEFAULT_CONFIG_PATH
from src.monitoring import metrics, report_metrics
from src.monitoring.traffic import TrafficLog, normalize_mode, utc_now

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("flight-delay-api")


def serving_settings() -> dict:
    """Model location and identity. The environment overrides the configuration."""
    project = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    config = project["serving"]
    aliases = project.get("compatibility", {}).get("environment", {})

    def environment(name, default=None):
        value = os.environ.get(name)
        if value is None and name in aliases:
            value = os.environ.get(aliases[name])
        return default if value is None else value

    if config["fallback_class"] not in CLASSES:
        raise RuntimeError(f"serving.fallback_class must be one of {CLASSES}")
    return {
        "path": Path(os.environ.get("MODEL_PATH") or config["model_path"]),
        "name": os.environ.get("MODEL_NAME") or config["model_name"],
        "version": os.environ.get("MODEL_VERSION") or "unknown",
        "fallback_class": config["fallback_class"],
        "traffic_dir": Path(os.environ.get("TRAFFIC_DIR") or config["traffic_dir"]),
        "reports_dir": Path(os.environ.get("REPORTS_DIR") or config["reports_dir"]),
        "period_classify": environment("PERIOD_CLASSIFY", "0") == "1",
        "period_model_root": environment("PERIOD_MODEL_ROOT"),
        "bts_archive": Path(environment("BTS_ARCHIVE_DIR", "/app/bts")),
        "feature_cache": Path(environment("FEATURE_CACHE_DIR", "/app/cache/features")),
        "feature_cache_bytes": int(
            environment("FEATURE_CACHE_MEMORY_BYTES", str(64 * 1024**2))
        ),
        "max_period_days": int(environment("PERIOD_MAX_DAYS", "7")),
    }


def load_model(path: Path):
    """Load the pipeline, or stop the service with a clear error."""
    if not path.is_file():
        raise RuntimeError(f"Model file not found: {path}. Set MODEL_PATH.")
    try:
        return joblib.load(path)
    except Exception as error:
        raise RuntimeError(f"Could not load model from {path}: {error}") from error


@asynccontextmanager
async def lifespan(service: FastAPI):
    settings = serving_settings()
    service.state.model = load_model(settings["path"])
    service.state.model_name = settings["name"]
    service.state.model_version = settings["version"]
    service.state.fallback_class = settings["fallback_class"]
    service.state.traffic = TrafficLog(settings["traffic_dir"])
    service.state.period = None
    service.state.period_classify = settings["period_classify"]
    service.state.max_period_days = settings["max_period_days"]
    if model_root := settings["period_model_root"]:
        from src.api.period import PeriodPredictor

        service.state.period = PeriodPredictor(
            Path(model_root),
            settings["bts_archive"],
            settings["feature_cache"],
            settings["feature_cache_bytes"],
        )
    if service.state.period_classify:
        if service.state.period is None:
            raise RuntimeError("PERIOD_CLASSIFY=1 requires PERIOD_MODEL_ROOT")
        service.state.model_name = os.environ.get("MODEL_NAME") or "laia-delay-severity"
        service.state.model_version = service.state.period.version
    metrics.set_model(service.state.model_name, service.state.model_version)
    report_metrics.watch(settings["reports_dir"])
    logger.info("Loaded model %s %s", settings["name"], settings["version"])
    try:
        yield
    finally:
        service.state.period_classify = False
        service.state.period = None


app = FastAPI(
    title="Flight Delay Severity Prediction API",
    description=(
        "Batch predictions of flight delay severity (/classify) and delayed true "
        "outcomes from the evaluation service (/labels)."
    ),
    version="0.1.0",
    lifespan=lifespan,
)
metrics.instrument(app)


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, error: RequestValidationError):
    """Every invalid request is a 400 naming the field, without echoing its data."""
    detail = [
        {"loc": list(item["loc"]), "msg": item["msg"], "type": item["type"]}
        for item in error.errors()
    ]
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST, content={"detail": detail}
    )


@app.get("/health", status_code=status.HTTP_200_OK)
def health_check():
    """Report that the service is ready and which model it loaded."""
    return {
        "status": "ok",
        "service": "flight-delay-api",
        "model": {
            "name": app.state.model_name,
            "version": app.state.model_version,
        },
    }


@app.post(
    "/predict-period",
    summary="Replay baseline feature pipeline over published BTS service dates",
)
def predict_period(payload: PeriodRequest):
    predictor = getattr(app.state, "period", None)
    if predictor is None:
        raise HTTPException(
            status_code=503, detail="feature pipeline period prediction is disabled"
        )
    span = (payload.end_date - payload.start_date).days + 1
    maximum = app.state.max_period_days
    if not 1 <= span <= maximum or payload.start_date < predictor.start:
        raise HTTPException(
            status_code=400,
            detail=f"Expected 1–{maximum} service days from {predictor.start}",
        )
    result = predictor.predict(payload)
    if result["status"] == "unavailable":
        retryable = any(
            row.get("reason")
            in {"archive_or_cache_busy", "partition_preparation_failed"}
            for row in result["coverage"]
        )
        return JSONResponse(status_code=503 if retryable else 424, content=result)
    return result


def store_predictions(entry: dict) -> None:
    """Runs after the response is sent; a storage failure never fails /classify."""
    try:
        app.state.traffic.append("predictions", entry)
    except Exception:
        logger.exception(
            "Could not store predictions of request %s", entry["request_id"]
        )


@app.post(
    "/classify",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    summary="Predict arrival delay severity for a batch of flight records",
)
def classify_flights(
    payload: PredictionRequest, background: BackgroundTasks
) -> PredictionResponse:
    """
    Returns one class per instance, in input order: 'on_time', 'moderate_delay'
    or 'severe_delay'. The loaded pipeline applies the same feature function as
    training, so there is no train/serve skew. An instance that cannot be
    classified gets the configured fallback class instead of failing the batch.
    """
    started = time.perf_counter()
    received_at = utc_now()
    mode = normalize_mode(payload.mode)
    if getattr(app.state, "period_classify", False):
        result = app.state.period.classify(payload.instances, app.state.fallback_class)
    else:
        result = classify(app.state.model, payload.instances, app.state.fallback_class)
    elapsed = time.perf_counter() - started
    latency_ms = round(elapsed * 1000, 1)
    metrics.observe_classification(
        mode,
        result.classifications,
        result.fallback,
        dict(result.discarded_fields),
        elapsed,
    )

    logger.info(
        "classify request_id=%s mode=%s instances=%d fallback=%d latency_ms=%s",
        payload.request_id,
        mode,
        len(payload.instances),
        result.fallback,
        latency_ms,
    )
    if result.discarded_fields:
        logger.warning(
            "Discarded invalid values (field: instances): %s",
            dict(result.discarded_fields),
        )

    entry = {
        "received_at": received_at,
        "request_id": payload.request_id,
        "mode": mode,
        "model": {"name": app.state.model_name, "version": app.state.model_version},
        "latency_ms": latency_ms,
        "fallback": result.fallback,
        "discarded_fields": dict(result.discarded_fields),
        "classifications": result.classifications,
    }
    if result.probabilities is not None:
        entry["class_order"] = result.class_order
        entry["probabilities"] = result.probabilities
    # The sandbox sends the same January flights every 5 minutes: inputs are
    # kept only where they matter for drift.
    if mode == "live":
        entry["instances"] = payload.instances
    background.add_task(store_predictions, entry)
    return PredictionResponse(classifications=result.classifications)


@app.post(
    "/labels",
    response_model=LabelsReceipt,
    status_code=status.HTTP_200_OK,
    summary="Receive the true outcomes of a scored batch",
)
def receive_labels(payload: LabelsDelivery) -> LabelsReceipt:
    """
    Stores the delivery as received, by mode, for monitoring and retraining.
    Answers 500 when it cannot be stored, so a lost delivery is visible.
    """
    entry = {
        "received_at": utc_now(),
        **payload.model_dump(),
        "mode": normalize_mode(payload.mode),
    }
    try:
        app.state.traffic.append("labels", entry)
    except Exception:
        logger.exception("Could not store labels of request %s", payload.request_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not store labels.",
        )
    metrics.observe_labels(entry["mode"])
    logger.info("labels request_id=%s mode=%s", payload.request_id, entry["mode"])
    return LabelsReceipt(request_id=payload.request_id)
