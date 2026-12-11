"""Period reads and monthly scheduling of the feature-selection dataset."""

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as pads

from src.features import selection_dataset as sd

FRAME = pd.DataFrame(
    {
        "FL_DATE": pd.to_datetime(["2022-01-30", "2022-02-01", "2022-03-02"]),
        "ORIGIN": ["JFK", "LAX", "BOS"],
    }
)


def test_period_rows_read_frames_and_parquet_datasets_alike(tmp_path):
    start, end = pd.Timestamp("2022-01-31"), pd.Timestamp("2022-03-02")
    frame = sd._period_rows(FRAME, start, end)
    assert frame.ORIGIN.tolist() == ["LAX"]
    pads.write_dataset(pa.Table.from_pandas(FRAME), tmp_path, format="parquet")
    dataset = pads.dataset(tmp_path, format="parquet")
    read = sd._period_rows(dataset, start, end, columns=["ORIGIN"])
    assert read.ORIGIN.tolist() == ["LAX"]


def test_history_bounds_cover_the_rolling_windows():
    month = pd.Period("2022-02", "M")
    assert sd.history_month_bounds(month) == (
        pd.Timestamp("2022-01-29"),
        pd.Timestamp("2022-03-02"),
    )
    assert sd.month_source(FRAME, month).ORIGIN.tolist() == ["JFK", "LAX"]
    day = pd.Timestamp("2022-02-02")
    assert sd.history_day_start("2022-02-01", day) == pd.Timestamp("2022-02-01")
    assert sd.history_day_start("2022-01-01", day) == pd.Timestamp("2022-01-30")


def test_prepare_months_groups_days_by_month(monkeypatch):
    days = list(pd.to_datetime(["2022-01-30", "2022-01-31", "2022-02-01"]))

    def months(group, cache_month):
        return [day.month for day in group]

    assert sd.prepare_months([], months, 2) == []
    assert sd.prepare_months(days, months, 1) == [[1, 1], [2]]
    monkeypatch.setattr(sd, "cpu_count", lambda: 4)
    plenty = type("Memory", (), {"available": 16 * 1024**3})
    monkeypatch.setattr(sd.psutil, "virtual_memory", lambda: plenty)
    assert sorted(sd.prepare_months(days, months, 4)) == [[1, 1], [2]]
