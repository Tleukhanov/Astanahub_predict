# DemandIQ v0.1.0 experiment protocol

## Source and transformation

Fabian Taigel (2019), [Restaurant Sales Data with Features v1](https://doi.org/10.17632/xv5kp6mxv7.1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [file metadata](https://data.mendeley.com/public-api/datasets/xv5kp6mxv7/files?folder_id=root&version=1) identifies `data_preprocessed.csv` (962,803 bytes), SHA-256:

```text
eb7d66f029043e000016015666410ab0b6921d268b20c290a01b1c8949673e8b
```

The semicolon-delimited file has 760 rows and 293 columns. Parse `DEMAND_DATE` as month.day.year, consistent with the source weekday flags. Use CALAMARI, FISCH, GARNELEN, HAEHNCHEN, KOEFTE, LAMM and STEAK. Their sum matches `TOTAL` on every observed day. Missing dates are 2013-12-25, 2014-12-24 through 2014-12-26 and 2014-12-31. Do not infer closure or zero demand. No synthetic observations enter the backtest.

The separate `clean_events` helper is tested on fictional single-site snapshots, not used to reconstruct receipts from the published daily data. It keeps the latest version of each site/order/line, rejects conflicting versions, and treats a return as a replacement status. Separately issued partial refunds require a different mapping. A closure masks the day; a stop or missing marker masks the dish-day.

## Time boundaries

At the end of local day `t` (Europe/Berlin), assume that day's sales are available. For target `t+h`, the most recent matching weekday is `t - ((-h) mod 7)` days. Three additional lags step back by seven days each. Trailing means end at `t`. Neither source-derived predictors nor future weather enter the model.

Fit through 2015-07-18 by target date. Start rolling origins on 2015-07-18. Validate on targets through 2015-09-12 and test on 2015-09-13 through 2015-11-07. Require the actual and a complete 28-day feature history for scoring. Longer horizons have fewer initial validation targets. Weights are fixed. For horizons above one, some early test targets have origins before validation ends; these scores compare fixed candidate models retrospectively. Interval coverage only includes origins at or after the validation cutoff.

LightGBM uses absolute-error loss, 100 trees, 15 leaves, learning rate 0.05, seed 42, deterministic column-wise training and one thread. Dish is categorical. Clamp predictions to zero. Select the lowest validation dish WAPE at horizon one. For each dish and horizon, add and subtract the validation absolute-error 90th percentile (`higher` interpolation), clipping the lower endpoint to zero. This empirical interval has no coverage guarantee.

For the operational export only, incomplete history or fewer than four positive days in the last 28 triggers a weekday average. A missing weekday requires manual input and blocks an incomplete draft. This fallback was not needed at the last Stuttgart origin.

## Evaluation windows

`scores.csv` preserves the retrospective `test` split by target date (56 dates, 392 dish-days per horizon). For `post_selection`, keep only test rows issued at or after the end of 2015-09-12, when model selection and interval calibration are complete. The selected model in `selection.json` and both alternatives use the same rows; no second selection is performed. `coverage.csv` uses this same strict sample. At horizon `h`, the first eligible target is `2015-09-12 + h days`. Only observed targets through 2015-11-07 count.

| Horizon | Strict dates | Strict dish-days | LightGBM dish WAPE: test | LightGBM dish WAPE: post_selection |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 56 | 392 | 28.16% | 28.16% |
| 2 | 55 | 385 | 28.25% | 28.29% |
| 3 | 54 | 378 | 28.21% | 28.23% |
| 4 | 53 | 371 | 28.26% | 28.49% |
| 5 | 52 | 364 | 28.20% | 28.47% |
| 6 | 51 | 357 | 28.26% | 28.59% |
| 7 | 50 | 350 | 28.34% | 28.87% |
| 8 | 49 | 343 | 29.08% | 29.87% |
| 9 | 48 | 336 | 29.13% | 29.73% |
| 10 | 47 | 329 | 29.11% | 29.93% |
| 11 | 46 | 322 | 29.10% | 29.92% |
| 12 | 45 | 315 | 29.07% | 29.84% |
| 13 | 44 | 308 | 29.18% | 30.19% |
| 14 | 43 | 301 | 29.22% | 30.41% |

The differences come from the evaluation windows, not changes to the forecasts. At horizon 14 the aggregate WAPE changes from 15.48% to 16.92%.

## Scoring

Let `e = prediction − actual`. WAPE is `100 × sum(abs(e)) / sum(actual)`, MAE is `mean(abs(e))`, and signed bias is `mean(e)`. Relative improvement is `100 × (1 − model WAPE / weekly WAPE)`. Zero denominators yield an unavailable ratio, not a perfect score. For the seven-dish aggregate, sum predictions and actuals by target date within a horizon first.

## Procurement assumptions

Calculate gross grams per serving. Nested recipes specify gross inputs per 1,000 g of usable output. Sum contributions across dishes before rounding daily requirements up to integer grams. Invalid recipes, cycles, incompatible supply units or unknown stock block the draft.

Consume the earliest-expiring lots first. Expiry is the last usable day. Confirmed receipts arrive before consumption and are assumed usable through the window. `order`, `draft`, `scenario` and the dashboard requests accept `policy`:

- `lost_sales` (restaurant default): at the end of each day **before** arrival, add that day's unmet quantity to `lost_sales_g` and clear it. Later receipts cannot serve those missed meals.
- `backorder`: keep the unfilled quantity as an obligation until stock is available. `lost_sales_g` is zero.

`need_g` always includes the full forecast. `early_g` is the peak pre-delivery shortfall before clearing losses, not the sum of lost sales over multiple days. `shortage_day` is the first projected shortage without the proposed order. For example, 3,000 g needed on day one with no stock, reserve or later demand gives a 3,000 g warning under both policies. With 1,000 g packs and no minimum, a day-two delivery requires zero packs under `lost_sales` and three under `backorder`.

From arrival onward the proposed order can still prevent shortages. Order enough for the greater of the peak outstanding demand from arrival onward and the closing deficit including reserve. Apply the minimum only to positive deficits, then round up to whole packs. Manual under-ordering is reported separately from pre-delivery losses.

The dashboard stores the original recommendation, scenario, manual overrides and model identity in a local SQLite confirmation. Uniqueness applies to the serialized payload, not a supplier-side order identifier.
