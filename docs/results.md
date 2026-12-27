# Results, method and limits

## Backtest

Rolling origin on 4,699 products: 10 origins four weeks apart (training cut-offs 2011-01-31 to
2011-10-10), retrained at each one on past data only, scored on the following 1 to 8 weeks (232,032
forecasts). Full numbers, per horizon and per fold: [`backtest.json`](backtest.json).

| Method | Pinball loss | WAPE | Inside P10 to P90 (target 80%) | Below P10 / above P90 (target 10% each) |
|---|---|---|---|---|
| **ShelfSignal** | **0.173** | **49.2%** | 78.7% | 8.4% / 13.0% |
| ShelfSignal before range calibration | 0.170 | 48.9% | 70.2% | 18.3% / 11.5% |
| Exponential smoothing (alpha 0.25) | 0.197 | 53.9% | 80.6% | 8.7% / 10.7% |
| 8-week median | 0.199 | 54.2% | 81.4% | 7.9% / 10.6% |
| 4-week moving average | 0.209 | 57.4% | 80.2% | 9.2% / 10.6% |
| Last week repeated | 0.268 | 75.0% | 79.6% | 9.6% / 10.8% |

Pinball loss is the mean over P10, P50 and P90, divided by total units sold. Lower is better for
pinball and WAPE. Every simple method gets P10/P90 ranges built from its own past errors, so they
are compared on equal terms. Their settings (alpha 0.25, 8 weeks, 4 weeks) are fixed in
[`model.py`](../src/shelfsignal/model.py) and were not tuned on the test weeks.

**Where it wins:** lower pinball loss and WAPE than all four simple methods in all 10 folds and at
all 8 horizons. Pinball loss is 12% below exponential smoothing, the strongest of them.

**Range calibration (a trade-off).** The raw model's range held only 70% of actuals. P10 and P90
are now shifted by the errors of models trained 8, 12 and 16 weeks before the cut-off, using only
weeks that were already known (a conformal adjustment, per horizon).

- The rule for adopting it was fixed beforehand: on the latest 7 folds, coverage must move towards
  80% without worse pinball loss. On those folds coverage went from 71.0% to 77.4% and pinball loss
  from 0.1673 to 0.1671.
- On the first 3 folds, where the calibration models had less than a year of history, coverage went
  from 68.5% to 81.4% but pinball loss got clearly worse (0.178 to 0.192). That is why the 10-fold
  total above is 2% worse than without calibration.
- A retrain now fits four sets of models instead of one.

**Where it loses:**
- **Error is large in absolute terms.** A 49% WAPE means individual product forecasts are often far
  off, and one week ahead is the hardest (67%).
- **The range is still not exact.** Actual demand exceeds P90 13% of the time instead of 10%, which
  is the side that causes stockouts. The simple methods' ranges are slightly closer to target.

## How it works

![Architecture. Training: UCI Online Retail II lines become weekly demand per product; LightGBM quantile models are trained and calibrated, then scored on a 12-week holdout. Every candidate is recorded in the registry and the champion is replaced only if the candidate wins. A drift check compares recent demand using the champion and records its result. Serving: an uploaded sales and stock CSV goes to FastAPI, which forecasts with the champion model; reorder rules then produce the list shown on the dashboard and downloadable as CSV.](architecture.svg)

- **Model.** One LightGBM model per quantile, shared by all products. Demand is divided by each
  product's recent sales level, and the horizon is a feature, so multi-week totals are forecast
  directly (weekly quantiles cannot simply be added up).
- **Reorder rules** (`inventory.py`). *Urgent*: likely (P50) to run out before a new order arrives.
  *Reorder*: the high (P90) demand over lead time plus one week exceeds stock; the order quantity is
  that gap. *Revenue at risk* is price × expected unmet demand, approximated from the three
  quantiles (0.3, 0.4, 0.3 weights).
- **Promotion gate** (`registry.py`). A retrain trains on all but the last 12 weeks and replaces the
  champion only if it lowers pinball loss by at least 0.5% on those weeks. The model that was scored
  is the one that serves. The first model must beat the moving-average baseline.
- **Drift check.** Population stability index of the last 8 weeks of weekly demand against the 26
  weeks before the champion's training cut-off (flag above 0.2), plus interval coverage (flag
  outside 70 to 90%).

## Limitations

- Stock levels, lead times and stock already on order are not in the data. Demo stock is made up,
  lead time is your input, and on-order stock is ignored.
- Sales are not demand: weeks where a product was out of stock look like low demand.
- Trained on one UK gift retailer from 2009 to 2011, with about two years of history, so only one
  earlier Christmas to learn from. Accuracy on your data is unknown; the page does not backtest
  uploads.
- No promotions, price changes or holidays as inputs.
- The demo sample is the top 300 products by recent volume. A retrain in the web app is judged on
  those only, so a model that wins there may be worse on slower products.
- On hosts with temporary disks, retrained models are lost on restart and the shipped one returns.
- There is no user login. Do not upload confidential data to an instance you do not control.
  The app sends security headers but not HSTS; set that where HTTPS is terminated.
- Retraining has not been tested inside a 512 MB container.
- The range calibration depends on the season: errors measured in one season may not fit the next.
- Data preparation removes a sale if it is later cancelled, even if the cancellation came after a
  backtest origin, so the backtest's history is slightly cleaner than it would have been live.
