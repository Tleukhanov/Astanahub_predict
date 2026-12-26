from hashlib import sha256
from io import BytesIO
from pathlib import Path
from subprocess import run
from zipfile import ZipFile

import pandas as pd

URL = "https://data.mendeley.com/public-api/zip/xv5kp6mxv7/download/1"
HASH = "eb7d66f029043e000016015666410ab0b6921d268b20c290a01b1c8949673e8b"
DISHES = "CALAMARI FISCH GARNELEN HAEHNCHEN KOEFTE LAMM STEAK".split()


def load(path=Path("data/source.zip")):
    if not path.exists():
        archive = run(["curl", "-fsSL", "--max-time", "45", "--max-filesize",
                       "2000000", URL], check=True, stdout=-1).stdout
    else:
        archive = path.read_bytes()
    with ZipFile(BytesIO(archive)) as source:
        raw = source.read("data_preprocessed.csv")
    if sha256(raw).hexdigest() != HASH:
        raise ValueError("Unexpected Stuttgart dataset version")
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(archive)
    rows = pd.read_csv(BytesIO(raw), sep=";", encoding="latin1")
    rows.index = pd.to_datetime(rows.DEMAND_DATE, format="%m.%d.%Y")
    daily = rows[DISHES].asfreq("D")
    return daily, {
        "source": "Fabian Taigel, doi:10.17632/xv5kp6mxv7.1, CC BY 4.0",
        "sha256": HASH, "timezone": "Europe/Berlin", "site": "Stuttgart",
        "input_days": len(rows), "input_portions": int(rows.TOTAL.sum()),
        "output_dish_days": int(daily.count().sum()),
        "output_portions": int(daily.sum().sum()),
        "missing_days": daily.index[daily.isna().any(axis=1)].strftime("%F").tolist(),
        "zero_sales": int(daily.eq(0).sum().sum()), "excluded_rows": 0,
    }


def clean_events(events, start, end):
    """Normalize one complete single-site event snapshot, not incremental deltas."""
    key = ["site", "order", "line"]
    required = key + ["version", "local_time", "timezone", "dish", "quantity",
                      "status", "availability"]
    if (not {"price", "channel"}.issubset(events.columns)
            or events[required].isna().any().any() or events.site.nunique() != 1
            or events.timezone.nunique() != 1
            or not events.status.isin(["sale", "return", "cancel", "deleted"]).all()
            or not events.availability.isin(["open", "closed", "stop", "missing"]).all()
            or not pd.api.types.is_integer_dtype(events.version)
            or not events.quantity.between(0, 1e9).all()):
        raise ValueError("Invalid event snapshot")
    unique = events.drop_duplicates()
    if unique.duplicated(key + ["version"]).any():
        raise ValueError("Conflicting event versions")
    latest = unique.sort_values("version").drop_duplicates(key, keep="last").copy()
    local = pd.to_datetime(latest.local_time).dt.tz_localize(latest.timezone.iloc[0])
    latest["date"] = local.dt.tz_localize(None).dt.normalize()
    dates = pd.date_range(start, end)
    if not latest.date.isin(dates).all():
        raise ValueError("Event outside snapshot")
    sales = latest[latest.status.eq("sale") & latest.availability.eq("open")]
    values = sales.groupby(["date", "dish"]).quantity.sum().unstack()
    daily = values.reindex(index=dates, columns=sorted(latest.dish.unique()))
    for row in latest[latest.availability.ne("open")].itertuples():
        if row.availability == "closed":
            daily.loc[row.date] = float("nan")
        else:
            daily.loc[row.date, row.dish] = float("nan")
    return daily, {
        "rows_before": len(events), "quantity_before": events.quantity.sum(),
        "duplicates": len(events)-len(unique), "superseded": len(unique)-len(latest),
        "statuses": latest.status.value_counts().to_dict(),
        "availability": latest.availability.value_counts().to_dict(),
        "rows_after": len(sales), "dish_days_after": int(daily.count().sum()),
        "quantity_after": daily.sum().sum(),
        "unknown_cells": int(daily.isna().sum().sum()),
    }
