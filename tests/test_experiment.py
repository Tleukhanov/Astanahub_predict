from datetime import timedelta

import pandas as pd

from restaurant_forecast.experiment import features, FEATURES, compare, evaluation_windows
from restaurant_forecast.forecasting import END, VALID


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
