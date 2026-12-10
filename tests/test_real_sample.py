"""The data contract and the pipeline hold on real BTS flights.

tests/data/flights_sample.parquet has 260 rows of data/raw with every ingested
column: from July 2022 and December 2023, 40 flights of each delay class and
5 cancelled and 5 diverted flights (pandas ``sample``, ``random_state=12``).
"""

import json
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from src.api.app import app
from src.data import contract
from src.data.preprocessor import CLASSES, TARGET_COLUMN, build_training_frame

SAMPLE = Path(__file__).parent / "data" / "flights_sample.parquet"
RAW = pd.read_parquet(SAMPLE)


def test_raw_values_satisfy_the_contract():
    contract.validate_values(RAW)


def test_training_frame_drops_cancelled_and_diverted_and_keeps_every_class():
    data = build_training_frame(RAW)

    assert data[TARGET_COLUMN].value_counts().to_dict() == dict.fromkeys(CLASSES, 80)


def test_classify_predicts_every_flown_flight_without_fallback(smoke_model):
    flown = RAW[RAW["CANCELLED"].eq(0) & RAW["DIVERTED"].eq(0)]
    columns = [c for c in contract.REQUEST_COLUMNS if c in RAW.columns]
    sent = flown[columns].assign(FL_DATE=flown["FL_DATE"].dt.strftime("%Y-%m-%d"))
    instances = json.loads(sent.to_json(orient="records"))

    response = TestClient(app).post("/classify", json={"instances": instances})

    assert response.json()["classifications"] == list(smoke_model.predict(flown))
