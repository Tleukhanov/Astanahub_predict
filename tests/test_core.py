import pandas as pd
import pytest

from restaurant_forecast.data import clean_events
from restaurant_forecast.forecasting import metrics, weekly
from restaurant_forecast.purchasing import Supply, draft, order


def test_snapshot():
    base = dict(site="x", order="o", line=1, version=1, dish="a", quantity=2,
                price=50, channel="hall", local_time="2025-01-01 15:00",
                timezone="Asia/Almaty", status="sale", availability="open")
    events = pd.DataFrame([base, base | dict(line=2), base | dict(line=3),
                           base | dict(line=3, version=2, status="return"),
                           base | dict(line=4, status="cancel"),
                           base | dict(line=5, dish="b", availability="stop"),
                           base | dict(line=6, quantity=0, local_time="2025-01-03 15:00")])
    def snapshot(frame):
        return clean_events(frame, "2025-01-01", "2025-01-03")
    daily, report = snapshot(events)
    pd.testing.assert_frame_equal(daily, snapshot(pd.concat([events]*2))[0])
    assert daily.a.iloc[0] == 4 and daily.b.isna().all()
    assert pd.isna(daily.a.iloc[1]) and daily.a.iloc[2] == 0
    assert report["statuses"]["return"] == report["superseded"] == 1
    with pytest.raises(ValueError, match="Conflicting"):
        snapshot(pd.concat([events, events.assign(quantity=8)]))


def test_weekly_calendar():
    series = pd.DataFrame({"a": range(12)}, index=pd.date_range("2025-01-01", periods=12))
    pred = weekly(series.iloc[:8], 14)
    assert list(pred.a) == list(range(1, 8))*2
    assert pd.isna(weekly(series.iloc[:8].drop(series.index[1]), 1).iloc[0, 0])


def test_metrics():
    y = pd.Series([0, 4])
    assert metrics(y, pd.Series([1, 3]))["wape"] == 50
    assert metrics(y*0, y)["wape"] is None
    assert metrics(y*0, y)["mae"] == 2


def test_control():
    result = order([6000, 12000], Supply(5000, 2000, 2000, 4000), policy="backorder")
    assert (result["deficit_g"], result["packs"], result["order_g"]) == (15000, 8, 16000)
    assert result["early_g"] == 1000
    assert order([0, 0], Supply(1, 0, 2, 4))["packs"] == 0
    assert order([0, 1], Supply(0, 0, 2, 5))["packs"] == 3


def test_receipts():
    s = Supply(1, 0, 1, 0, ((1, 9, False), (2, 7, True), (3, 9, True)))
    result = order([5, 4], s, policy="backorder")
    assert result["early_g"] == 4 and result["order_g"] == 1
    lost = order([5, 4], s)
    assert lost["lost_sales_g"] == 4 and lost["surplus_g"] == 3


def test_shared_stock():
    frame = pd.DataFrame({"STEAK": [10, 10], "KOEFTE": [10, 10]})
    row, = draft(frame)
    assert row["need_g"] == 8000 and row["order_g"] == 4000
    with pytest.raises(ValueError, match="Unknown stock"):
        list(draft(frame, supplies={"beef": Supply(None, 0, 1, 0)}))
