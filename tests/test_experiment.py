from datetime import timedelta

import pandas as pd

from restaurant_forecast.experiment import features, FEATURES, compare, evaluation_windows
from restaurant_forecast.forecasting import baseline, END, VALID


def test_future_invariance_all_horizons():
    dates = pd.date_range("2025-01-01", periods=50)
    daily = pd.DataFrame({"x": range(50)}, index=dates)
    def at_cutoff():
        rows = features(daily)
        return rows[rows.origin == dates[35]].reset_index(drop=True)
    before = at_cutoff()
    daily.iloc[36:] = 9999
    after = at_cutoff()
    pd.testing.assert_frame_equal(before[FEATURES], after[FEATURES])
    assert before.actual.ne(after.actual).all()
    assert after.weekly.tolist() == list(range(29, 36))*2


def test_aggregate_before_absolute_error():
    sample = pd.DataFrame(dict(date=["d", "d"], h=[1, 1], actual=[1, 3],
                               weekly=[2, 2], mean4=[1, 3], lgbm=[1, 3]))
    scores = compare(sample, "test")
    assert scores.wape.tolist() == [50, 0, 0, 0, 0, 0]
    assert scores.improvement.iloc[1] == 100
    assert pd.isna(scores.improvement.iloc[-1])


def test_horizons_use_only_known_history():
    dates = pd.date_range("2025-01-01", periods=60)
    daily = pd.DataFrame({"x": range(1, 61)}, index=dates)
    rows = features(daily)
    origin = dates[30]
    at_origin = rows[rows.origin == origin].set_index("h")
    for h in range(1, 15):
        lag0 = (-h) % 7
        assert at_origin.loc[h, "week0"] == daily.x.iloc[30-lag0]
        assert at_origin.loc[h, "week1"] == daily.x.iloc[30-lag0-7]
        assert at_origin.loc[h, "avg7"] == daily.x.iloc[24:31].mean()
    daily.loc[dates[31]:, "x"] = 0
    later = features(daily)
    later = later[(later.origin == origin) & (later.date.isin(dates[31:]))]
    pd.testing.assert_frame_equal(at_origin.reset_index()[FEATURES],
                                  later.reset_index(drop=True)[FEATURES])


def test_missing_observations_propagate_through_lags_and_baseline():
    dates = pd.date_range("2015-06-01", periods=150)
    gap = pd.DataFrame({"x": range(150)}, index=dates)
    gap.loc[dates[17], "x"] = float("nan")
    rows = features(gap)
    indexed = rows.set_index(["origin", "h"])
    origin = dates[23]
    # For horizon one, the latest matching weekday is six days before origin.
    assert pd.isna(indexed.loc[(origin, 1), "week0"])
    assert indexed.loc[(origin, 1), "week1"] == 10
    assert pd.isna(indexed.loc[(origin, 1), "avg28"])
    scored = rows.dropna(subset=FEATURES + ["actual"]).set_index(["origin", "h"])
    assert (origin, 1) not in scored.index
    assert indexed.loc[(dates[24], 1), "week0"] == 18
    base = baseline(gap)
    assert base.date.isin([dates[17]]).sum() == 0
    assert base.date.isin(dates[18:46]).sum() == 0
    assert set(base.date) == set(dates[48:150])
    assert len(base) == 102


def test_post_selection_includes_cutoff_and_excludes_unavailable_targets():
    day = timedelta(days=1)
    sample = pd.DataFrame({
        "origin": [VALID-day, VALID, VALID, END-day, END],
        "date": [VALID+day, VALID+2*day, VALID+day, END, END+day],
        "actual": [5, 6, None, 0, 7],
    })
    retrospective, strict = evaluation_windows(sample)
    assert retrospective.index.tolist() == [0, 1, 3]
    assert strict.index.tolist() == [1, 3]
