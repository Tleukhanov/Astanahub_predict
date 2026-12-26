import pandas as pd

TRAIN = pd.Timestamp("2015-07-18")
VALID = pd.Timestamp("2015-09-12")
END = pd.Timestamp("2015-11-07")


def weekly(history, horizon):
    if not 1 <= horizon <= 14:
        raise ValueError("Invalid horizon")
    offsets = [(i % 7) - 7 for i in range(horizon)]
    result = history.asfreq("D").iloc[offsets].copy()
    result.index = pd.date_range(history.index[-1], periods=horizon+1)[1:]
    return result


def metrics(actual, prediction):
    error = prediction - actual
    if error.isna().any() or not len(error):
        raise ValueError("Incomplete evaluation")
    return dict(wape=100*error.abs().sum()/actual.sum() if actual.sum() else None,
                mae=error.abs().mean(), bias=error.mean(), n=len(error))


def baseline(daily):
    daily = daily.asfreq("D")
    predicted = daily.shift(7)
    eligible = daily.rolling(28).count().shift().eq(28)
    rows = pd.concat([daily.stack().rename("actual"),
                      predicted.where(eligible).stack().rename("weekly")], axis=1)
    rows.index.names = ["date", "dish"]
    rows = rows.dropna().reset_index()
    rows = rows[rows.date.between(TRAIN + pd.Timedelta(days=1), END)].copy()
    rows["origin"] = rows.date - pd.Timedelta(days=1)
    rows["h"] = 1
    return rows


def operational_plan(history, prediction):
    """Apply low-history rules outside the model comparison."""
    history = history.asfreq("D").tail(28)
    result = prediction.copy()
    reasons = {}
    for dish in prediction:
        known = history[dish].dropna() if dish in history else pd.Series(dtype=float)
        if len(known) == 28 and known.gt(0).sum() >= 4:
            continue
        means = known.groupby(known.index.dayofweek).mean() if len(known) else {}
        result[dish] = [means.get(day.dayofweek, float("nan")) for day in result.index]
        reasons[dish] = "manual" if result[dish].isna().any() else "weekday_mean"
    return result, reasons
