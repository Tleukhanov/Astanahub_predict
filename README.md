# DemandIQ — Restaurant Demand Forecasting & Inventory Planning

## Overview

DemandIQ v0.1.0 is a local Python prototype that turns daily sales forecasts into a draft ingredient order. It combines a reproducible forecasting experiment with an interactive Russian and Kazakh dashboard. Sales come from a published restaurant dataset; recipes and inventory are synthetic.

## Business Problem

A manager deciding how much food to buy needs to know more than tomorrow's expected sales. Several dishes can draw from the same stock, products can expire, and the next delivery may arrive too late. DemandIQ traces a proposed order back to the dishes that consume each ingredient and flags shortages before delivery.

## Features

- Validate the source checksum, report missing dates and preserve observed zeros.
- Compare three forecasts on identical observations for horizons of 1–14 days.
- Inspect historical actuals, forecast ranges and last week's sales.
- Expand recipes, consume stock by expiry date and round orders to supplier packs.
- Change tomorrow's portions or override pack counts independently. Confirm a draft locally without placing an order.

## Architecture

```mermaid
flowchart LR
    A[Mendeley Data ZIP] --> B[data.py: daily sales and quality checks]
    B --> C[forecasting.py: weekly baseline]
    B --> D[experiment.py: rolling forecasts]
    C --> E[cli.py: baseline export]
    D --> F[Metrics and prediction CSVs]
    F --> G[demo.py: local dashboard]
    E --> H[purchasing.py: ingredient balances]
    D --> H
    G -->|Portion scenarios| H
    H --> I[Order CSVs]
    H -->|Recommendations| G
    G -->|Confirmed drafts| J[(Local SQLite)]
```

The modules run in one process. The dashboard uses Python's HTTP server on loopback and a standalone HTML page. See the [experiment protocol](docs/methodology.md) for the input contract, time boundaries and inventory assumptions.

## Dataset & Attribution

Fabian Taigel (2019), [Restaurant Sales Data with Features, version 1](https://doi.org/10.17632/xv5kp6mxv7.1), Mendeley Data. The **dataset** is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The source contains 760 observed days at one restaurant in Stuttgart, Germany, from 2013-10-04 to 2015-11-07. We retained the date and seven daily serving counts, aligned them to a calendar, and computed our own features. The resulting series contain 95,429 servings, 56 explicit zeros and five missing dates. We do not redistribute the source archive.

## Forecasting Methodology

| Method | Information available at the end of the forecast origin day |
| --- | --- |
| Seasonal Naive | Most recent observed week on the calendar, repeated for week two |
| Four-week mean | Mean of the last four corresponding weekdays |
| LightGBM | Dish, target weekday and month, horizon, four weekday lags, and trailing 7- and 28-day means |

One pooled LightGBM model predicts each horizon directly. Neither forecasts nor actual sales from the first forecast week are needed to predict the second. Source-provided lag, weather and total columns are excluded from the features.

## Temporal Validation

| Target dates | Purpose |
| --- | --- |
| Through 2015-07-18 | Fit model weights |
| 2015-07-19 – 2015-09-12 | Select by next-day dish WAPE and estimate interval widths |
| 2015-09-13 – 2015-11-07 | Final evaluation |

The forecast origin advances daily. Past observations become available for subsequent forecasts; model weights stay fixed. All methods use the same eligible rows. The last period was not used to select the model.

Use `split=post_selection` in `artifacts/scores.csv` for the selected model and its matched baselines. It requires `origin >= 2015-09-12` and test targets through 2015-11-07. The original `split=test` retains the target-date comparison, including some forecasts issued before selection at longer horizons. Both splits coincide for tomorrow. At day 14 the stricter window contains 301 rather than 392 dish-days: LightGBM WAPE is 30.41% rather than 29.22%. See [counts and scores for all horizons](docs/methodology.md#evaluation-windows).

## Experimental Results

Next-day forecasts on **392 dish-days over 56 test days**, from `artifacts/scores.csv` (`split=post_selection`, `h=1`). Lower WAPE is better. MAE and bias are measured in servings per dish-day.

| Method | WAPE by dish | Aggregate WAPE | MAE | Bias | Relative dish WAPE improvement |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seasonal Naive | 33.53% | 18.20% | 6.24 | −0.28 | Reference |
| Four-week mean | 29.47% | 15.09% | 5.48 | −0.83 | 12.12% |
| LightGBM | **28.16%** | **14.70%** | **5.24** | −1.49 | **16.01%** |

Dish WAPE pools absolute errors before dividing by total observed servings. Aggregate WAPE sums the seven dishes **within each day before** computing absolute errors. The aggregate is not necessarily the full restaurant menu.

LightGBM's relative improvement fell from 20.23% on validation to 16.01% on the final period. It underpredicted the daily total by 10.43 servings on average. Nominal 90% intervals covered 87.5% of next-day observations and 81.7% at day 14. The intervals understate uncertainty.

## Inventory Planning

The synthetic supplier arrives on day two, with the next replenishment opportunity on day four. For the 2015-11-07 forecast origin, STEAK and KOEFTE share beef stock:

| Three-day beef calculation | Quantity |
| --- | ---: |
| Required by recipes | 23.979 kg |
| Safety stock | 2 kg |
| On hand | 5 kg |
| Confirmed incoming supply | 1 kg |
| Pre-delivery lost sales (ingredient equivalent) | 2.838 kg |
| Net requirement | 17.141 kg |
| Draft order | 9 × 2 kg = 18 kg |

**2.838 kg is missing before delivery.** The restaurant default (`lost_sales`) reports this warning but excludes the missed meals from the later order. For demand that can be fulfilled later, `backorder` carries the shortage forward: 19.979 kg net, or 10 packs. These are scenario estimates, not measured lost sales.

## Dashboard

Select `2015-11-07`, enter `40` for STEAK and leave the field. The early beef shortage rises to 8.727 kg. Under `lost_sales`, the later order stays at 9 packs because the extra demand precedes delivery. Switch to `backorder` to see the recommendation increase to 13 packs. Switching policies clears manual pack overrides. Override to 14 packs and confirm. Repeating the identical confirmation returns the same SQLite record.

![Russian dashboard showing sales forecasts, pre-delivery shortages and a synthetic beef order](docs/images/dashboard.png)

## Quick Start

On Linux, install [uv](https://docs.astral.sh/uv/getting-started/installation/), `curl` and an OpenMP runtime such as `libgomp1`. The project requires Python 3.12. Run these commands from the repository root:

```bash
uv python install 3.12
uv sync --frozen
PYTHONPATH=src uv run --frozen python -m restaurant_forecast.demo
```

Open [localhost:8765](http://localhost:8765) or [127.0.0.1:8765](http://127.0.0.1:8765) after the experiment completes. The HTTP server binds to IPv4 loopback and accepts only these two host names with the listening port. Stop with Ctrl+C.

The first run downloads the [versioned ZIP](https://data.mendeley.com/public-api/zip/xv5kp6mxv7/download/1) to `data/source.zip`. Alternatively, download the ZIP from the [dataset page](https://data.mendeley.com/datasets/xv5kp6mxv7/1) and save it at that path without unpacking it. The loader checks the enclosed CSV's SHA-256 on every run. With dependencies installed and the ZIP cached, no network access is needed.

To reproduce the baseline and experiment without the web server:

```bash
PYTHONPATH=src uv run --frozen python -m restaurant_forecast.cli
PYTHONPATH=src uv run --frozen python -m restaurant_forecast.experiment
```

Inspect `artifacts/quality.json`, `baseline.csv`, `order.csv`, `predictions.csv`, `scores.csv`, `coverage.csv`, `intervals.csv` and `selected_order.csv` under `artifacts/`. Reruns replace generated reports. Confirmations persist separately in `artifacts/orders.sqlite`.

## Testing

```bash
uv lock --check
uv sync --frozen
uv pip check
uv run --frozen python -m pytest -q
```

Tests use small fictional examples and temporary storage. They do not require the dataset, credentials or network access after installation.

## Limitations

- One historical Stuttgart restaurant, seven dishes, no hourly breakdown, sales channels, prices or stockout history. Observed sales cannot establish uncensored demand or revenue-weighted menu coverage.
- Recipes, stock, reserves and deliveries are synthetic. The demo has one supplier and fixed delivery offsets. Forecast error is not a measure of waste reduction or savings.
- No production integrations, authentication, external order submission or multi-site isolation. The dashboard is a single-user local prototype.

## Roadmap

- Review the treatment of unmet demand, shelf life and supplier lead times.
- Assess forecast calibration and transferability on independent restaurant histories.
- Validate inventory assumptions against real operating records before operational use.
