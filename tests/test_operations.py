import sqlite3

import pandas as pd
import pytest

from restaurant_forecast.demo import confirm, scenario
from restaurant_forecast.forecasting import operational_plan


def test_cold_start():
    history = pd.DataFrame({"rare": [8] + [0]*27}, index=pd.date_range("2025-01-01", periods=28))
    pred = pd.DataFrame({"rare": [10], "new": [10]}, index=[pd.Timestamp("2025-01-29")])
    plan, flags = operational_plan(history, pred)
    assert plan.rare.iloc[0] == 2 and plan.new.isna().all()
    assert flags == {"rare": "weekday_mean", "new": "manual"}
    absent_weekday = history.copy()
    absent_weekday = absent_weekday[absent_weekday.index.dayofweek != 2]
    fallback, reasons = operational_plan(absent_weekday, pred[["rare"]])
    assert pd.isna(fallback.rare.iloc[0]) and reasons == {"rare": "manual"}


def test_confirmation(tmp_path):
    frame = pd.DataFrame(dict(origin="2025-01-01", date=["2025-01-02", "2025-01-03",
                              "2025-01-04"], h=[1, 2, 3], dish="STEAK", forecast=8.0))
    result = scenario(frame, {"STEAK": 40}, {"beef": 7})
    line, = result["lines"]
    assert (line["original_packs"], line["packs"], line["final_packs"]) == (2, 3, 7)
    assert line["lost_sales_g"] == 5000
    deferred = scenario(frame, {"STEAK": 40}, {"beef": 7}, policy="backorder")
    assert deferred["lines"][0]["packs"] == 5
    db = tmp_path / "orders.sqlite"
    assert confirm(result, db) == confirm(result, db)
    assert confirm(deferred, db) != confirm(result, db)
    assert confirm(scenario(frame, {}, {}), db) != confirm(result, db)
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT count(*) FROM confirmations").fetchone()[0] == 3


@pytest.mark.parametrize("changes,manual", [
    ({"STEAK": -1}, {}), ({"STEAK": 1.5}, {}), ({"STEAK": True}, {}),
    ({"NO_SUCH_DISH": 1}, {}), ({"STEAK": 40}, {"beef": 1}),
    ({"STEAK": 40}, {"beef": -1}), ({"STEAK": 40}, {"unknown": 1}),
    ({"STEAK": 40}, {"beef": True}),
])
def test_scenario_rejects_invalid_overrides(changes, manual):
    frame = pd.DataFrame(dict(origin="2025-01-01", date=["2025-01-02", "2025-01-03",
                              "2025-01-04"], h=[1, 2, 3], dish="STEAK", forecast=8.0))
    with pytest.raises(ValueError):
        scenario(frame, changes, manual)
    explicit_zero = scenario(frame, {"STEAK": 40}, {"beef": 0})
    assert explicit_zero["lines"][0]["final_g"] == 0
    assert explicit_zero["lines"][0]["short_g"] == explicit_zero["lines"][0]["deficit_g"]
