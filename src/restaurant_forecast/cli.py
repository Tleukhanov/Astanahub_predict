import json
from pathlib import Path

import pandas as pd

from .data import load
from .forecasting import END, VALID, baseline, metrics, weekly
from .purchasing import draft

OUT = Path("artifacts")


def main():
    daily, quality = load()
    OUT.mkdir(exist_ok=True)
    print(quality)
    (OUT / "quality.json").write_text(json.dumps(quality, indent=2))
    rows = baseline(daily)
    rows.to_csv(OUT / "baseline.csv", index=False)
    test = rows[rows.date > VALID]
    print(metrics(test.actual, test.weekly))
    forecast = weekly(daily.loc[:END], 3)
    forecast.to_csv(OUT / "forecast.csv", index_label="date")
    orders = pd.DataFrame(draft(forecast)).assign(
        version="weekly-v1", origin=END.date(), supplier="demo",
        arrival=forecast.index[1].date(), through=forecast.index[-1].date())
    orders.to_csv(OUT / "order.csv", index=False)
    print(orders.loc[orders.ingredient == "beef"].to_string(index=False))


if __name__ == "__main__":
    main()
