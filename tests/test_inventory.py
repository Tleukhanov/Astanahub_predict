import pandas as pd
import pytest

from restaurant_forecast.purchasing import Supply, draft, order


def test_lots_and_late_receipt():
    s = Supply(900, 0, 100, 0, ((3, 1000, True),), lots=((3, 500), (1, 400)))
    result = order([300, 750, 100], s)
    assert result["expired_g"] == 100
    assert result["order_g"] == 300
    assert result["surplus_g"] == 950


def test_partial_yield_and_cycle():
    frame = pd.DataFrame({"burger": [2, 3]})
    recipes = {"burger": {"patty": 100}, "patty": {"beef": 1200}}
    row, = draft(frame, recipes)
    assert row["need_g"] == 600
    recipes["patty"] = {"burger": 100}
    with pytest.raises(ValueError, match="cycle"):
        list(draft(frame, recipes))
    with pytest.raises(ValueError, match="unit"):
        order([0, 0], Supply(1, 0, 1, 0, unit="ml"))


def test_prearrival_demand_policy():
    supply = Supply(0, 0, 1000, 2000)
    needs = [3000, 0, 0]
    lost = order(needs, supply, arrival=2)
    deferred = order(needs, supply, arrival=2, policy="backorder")
    assert lost["early_g"] == deferred["early_g"] == 3000
    assert (lost["lost_sales_g"], lost["order_g"]) == (3000, 0)
    assert (deferred["lost_sales_g"], deferred["order_g"]) == (0, 3000)
    with pytest.raises(ValueError, match="policy"):
        order(needs, supply, policy="unknown")
