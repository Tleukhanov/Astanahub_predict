import pandas as pd
import pytest

from restaurant_forecast.purchasing import Supply, draft, order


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
    with pytest.raises(ValueError, match="Negative"):
        order([0, -1], Supply(1, 0, 1, 0))
    with pytest.raises(ValueError, match="lot balance"):
        order([0, 0], Supply(10, 0, 1, 0, lots=((1, 4),)))


def test_prearrival_losses_accumulate_but_peak_is_separate():
    supply = Supply(500, 0, 1000, 0)
    needs = [3000, 1000, 0]
    lost = order(needs, supply, arrival=3)
    assert (lost["early_g"], lost["lost_sales_g"], lost["order_g"]) == (2500, 3500, 0)
    deferred = order(needs, supply, arrival=3, policy="backorder")
    assert (deferred["early_g"], deferred["lost_sales_g"], deferred["order_g"]) == (3500, 0, 4000)


def test_daily_rounding_precedes_pack_and_minimum_decisions():
    frame = pd.DataFrame({"a": [1.2, 1.2], "b": [1.2, 1.2]})
    supplies = {"salt": Supply(0, 0, 10, 0)}
    row, = draft(frame, {"a": {"salt": 1}, "b": {"salt": 1}}, supplies)
    assert (row["need_g"], row["order_g"], row["surplus_g"]) == (6, 10, 7)
    empty = order([0, 0], Supply(0, 500, 300, 1000))
    assert (empty["deficit_g"], empty["packs"], empty["order_g"]) == (500, 4, 1200)
    with pytest.raises(ValueError, match="Incomplete"):
        list(draft(pd.DataFrame({"a": [float("nan"), 1]}), {"a": {"salt": 1}}, supplies))
    with pytest.raises(ValueError, match="Invalid norm"):
        list(draft(frame, {"a": {"salt": 0}, "b": {"salt": 1}}, supplies))
    ambiguous = {"a": {"broth": 10}, "b": {"salt": 1}, "broth": {"salt": 100}}
    with pytest.raises(ValueError, match="Missing or ambiguous"):
        list(draft(frame, ambiguous, supplies | {"broth": Supply(0, 0, 1, 0)}))
    with pytest.raises(ValueError, match="Unknown stock"):
        list(draft(frame, {"a": {"salt": 1}, "b": {"salt": 1}},
                   {"salt": Supply(None, 0, 1, 0)}))
