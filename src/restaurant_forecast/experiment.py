import json

import pandas as pd
from lightgbm import LGBMRegressor

from .cli import OUT
from .data import load
from .forecasting import TRAIN, VALID, END, metrics, operational_plan
from .purchasing import draft

MODELS = ["weekly", "mean4", "lgbm"]
LAGS = [f"week{i}" for i in range(4)]
FEATURES = ["dish", "weekday", "month", "h", *LAGS, "avg7", "avg28"]


def features(daily):
    """Each row is anchored at end-of-day origin, before joining labels."""
    daily = daily.asfreq("D")
    history = daily.stack(future_stack=True).rename("observed").to_frame()
    history.index.names = ["origin", "dish"]
    for window in (7, 28):
        history[f"avg{window}"] = daily.rolling(window).mean().stack(future_stack=True)
    frames = []
    for h in range(1, 15):
        frame = history.copy()
        lag = (-h) % 7
        for i, name in enumerate(LAGS):
            frame[name] = daily.shift(lag+7*i).stack(future_stack=True)
        frame["actual"] = daily.shift(-h).stack(future_stack=True)
        frame["h"] = h
        frames.append(frame.reset_index())
    rows = pd.concat(frames, ignore_index=True)
    rows["date"] = rows.origin + pd.to_timedelta(rows.h, unit="D")
    rows["weekday"] = rows.date.dt.weekday
    rows["month"] = rows.date.dt.month
    rows["dish"] = rows.dish.astype("category")
    rows["weekly"] = rows.week0
    rows["mean4"] = rows[LAGS].mean(axis=1)
    return rows


def compare(rows, split, forecasts=MODELS):
    records = []
    for h, group in rows.groupby("h"):
        total = group.groupby("date")[["actual", *forecasts]].sum()
        for scope, sample in [("dish", group), ("sum7", total)]:
            base = metrics(sample.actual, sample.weekly)["wape"]
            for name in forecasts:
                result = metrics(sample.actual, sample[name])
                score = result["wape"]
                gain = 100*(1-score/base) if base and score is not None else None
                records.append(dict(split=split, h=h, scope=scope, model=name,
                                    improvement=gain, **result))
    return pd.DataFrame(records)


def evaluation_windows(rows):
    """Keep the retrospective target-date comparison separate from deployable origins."""
    targets = rows[rows.date.gt(VALID) & rows.date.le(END)].dropna(subset=["actual"])
    return targets, targets[targets.origin.ge(VALID)]


def run(daily):
    rows = features(daily).dropna(subset=FEATURES)
    train = rows[rows.date.le(TRAIN)].dropna(subset=["actual"])
    model = LGBMRegressor(objective="regression_l1", learning_rate=.05,
                          num_leaves=15, n_estimators=100, random_state=42,
                          n_jobs=1, verbosity=-1, deterministic=True, force_col_wise=True)
    model.fit(train[FEATURES], train.actual, categorical_feature=["dish"])
    rows = rows[rows.origin.ge(TRAIN)].copy()
    rows["lgbm"] = model.predict(rows[FEATURES]).clip(min=0)
    validation = rows[rows.date.le(VALID)].dropna(subset=["actual"])
    scores = compare(validation, "validation")
    primary = scores.query("h == 1 and scope == 'dish'")
    winner = primary.loc[primary.wape.idxmin(), "model"]
    keys = ["h", "dish"]
    errors = validation.assign(error=(validation.actual-validation[winner]).abs())
    radius = errors.groupby(keys, observed=True).error.quantile(.90, interpolation="higher")
    evaluation, strict = evaluation_windows(rows)
    scores = pd.concat([scores, compare(evaluation, "test"),
                        compare(strict, "post_selection")], ignore_index=True)
    future = rows.loc[rows.origin.ge(VALID)].join(radius.rename("radius"), on=keys)
    future["low"] = (future[winner]-future.radius).clip(lower=0)
    future["high"] = future[winner]+future.radius
    known = future.loc[strict.index]
    coverage = known.actual.between(known.low, known.high).groupby(known.h).agg(["mean", "size"])
    return winner, rows, scores, future, coverage


def main():
    daily, _ = load()
    winner, rows, scores, future, coverage = run(daily)
    OUT.mkdir(exist_ok=True)
    scores.to_csv(OUT / "scores.csv", index=False)
    rows[["origin", "date", "h", "dish", "actual", *MODELS]].to_csv(
        OUT / "predictions.csv", index=False)
    coverage.to_csv(OUT / "coverage.csv")
    future[["origin", "date", "h", "dish", "actual", "weekly", "low", "high"]].assign(
        forecast=future[winner]).to_csv(OUT / "intervals.csv", index=False)
    (OUT / "selection.json").write_text(json.dumps({"winner": winner, "version": "v1"}))
    plan = future.query("origin == @END and h <= 3").pivot(
        index="date", columns="dish", values=winner)
    plan, reasons = operational_plan(daily.loc[:END], plan.reindex(columns=daily.columns))
    (OUT / "fallback.json").write_text(json.dumps(reasons))
    pd.DataFrame(draft(plan)).assign(version=winner+"-v1", origin=END.date(),
                                     arrival=plan.index[1].date(), through=plan.index[-1].date(),
                                     supplier="demo").to_csv(OUT / "selected_order.csv", index=False)
    print(scores.query("h == 1 and split != 'post_selection'").round(3).to_string(index=False))
    print(scores.query("split == 'post_selection' and model == @winner and scope == 'dish'")
          .round(3).to_string(index=False))
    print(winner, coverage.iloc[0].to_dict())
    print(plan.round(3))


if __name__ == "__main__":
    main()
