# ShelfSignal

**Upload your shop's sales and see what will run out, when, how much to reorder and how much money is at stake.**

**[Open the live demo](https://ompatelz.github.io/shelfsignal/)** (nothing to install; try your own sales CSV in the browser, or browse the demo: real sales data, made-up stock levels)

[![Reorder list with a mini forecast per product and one product's forecast chart](docs/screenshot.png)](https://ompatelz.github.io/shelfsignal/)

| Backtest on 232,032 forecasts | ShelfSignal | 4-week moving average |
|---|---|---|
| Pinball loss (lower is better) | **0.173** | 0.209 |
| Weighted error, WAPE | **49.2%** | 57.4% |
| Actuals inside the P10 to P90 range (target 80%) | 78.7% | 80.2% |

A 49% error means single products are often far off: see [where it loses](#results).

[![CI](https://github.com/ompatelz/shelfsignal/actions/workflows/ci.yml/badge.svg)](https://github.com/ompatelz/shelfsignal/actions/workflows/ci.yml)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)

A single "you will sell 300" forecast hides the risk. ShelfSignal forecasts a low, likely and high
value (P10, P50, P90) of each product's demand over the next 1 to 8 weeks, then turns that and your
stock on hand into an order quantity.

*The demo uses real sales data with **made-up stock levels** (the dataset has none), labelled as
"assumed" in the interface.*

![Demo: reorder list, product forecast, CSV download, upload and measured results](docs/demo.gif)

[Watch the demo as video (MP4)](docs/demo.mp4)

The live demo is a static site, rebuilt by GitHub Actions
([`scripts/build_demo.py`](scripts/build_demo.py)). The demo catalogue is replies recorded from the app.
A file you upload there is processed by this repository's own import, LightGBM model and reorder
code, run in your browser with [Pyodide](https://pyodide.org/): the page shows which columns it read
and what it skipped, then the reorder list.
A sales file has no stock levels, so until you add them the page says its stock is made up and
offers a stock sheet of your products to fill in and upload.

- The file is **not uploaded**: there is no server to receive it. The page's Content-Security-Policy,
  which the worker running Python inherits, allows connections only to the site itself and to the
  pinned Pyodide release on jsdelivr.
- Pyodide checks the hashes of the libraries it installs; the LightGBM wheel is installed separately,
  so the page checks its hash itself. The Pyodide runtime is trusted as served by jsdelivr.
- Python starts only when you ask for a list. The first run downloads about 33 MB.

## Quickstart

Needs [uv](https://docs.astral.sh/uv/). On Linux, LightGBM also needs `libgomp1`.

```bash
uv sync
uv run shelfsignal serve      # http://127.0.0.1:8000
```

The repository ships a trained model and a small data sample, so this works with no downloads.
Drag your own file onto the page (or click to choose it), or use curl:

```bash
curl -F sales=@src/shelfsignal/static/example-sales.csv -F lead_days=14 \
  http://127.0.0.1:8000/api/forecast
```

The page's **Download reorder list (CSV)** button saves every forecast product, with assumed stock
marked as such. Cells that a spreadsheet would run as formulas are prefixed with `'`, and cells containing
`;` or tabs are quoted so that they cannot split into new cells.

### Your files

| File | Required | Optional |
|---|---|---|
| Sales CSV | date, SKU or product name, quantity | unit price, description |
| Stock CSV | SKU or product name, stock on hand | lead time in days (1 to 49; blank uses the page's value) |

Dates in the future are refused. `NA` or `None` is read as a product code, but as an empty value
in number and date columns. Limits: 20 MB, 200,000 rows, 150 columns, 2,000 products, 5 years. A product needs at least 8 weeks
of history and a sale in the last 13 weeks.

- **Headers.** Common names are recognised, ignoring case, spaces and punctuation: for example
  `Created at`, `Lineitem quantity`, `Lineitem sku` and `Lineitem price` from a Shopify order export,
  or `Order Date`, `Product Code`, `Units Sold` and `Unit Price`. Other columns are not read. The full
  list is at the top of [`data.py`](src/shelfsignal/data.py). There is no manual column mapping: if
  a column is not found, the error lists what the file has, and you rename the header.
- **WooCommerce.** WooCommerce's own exports have no file with one row per order line. Order files
  from the plugin [Advanced Order Export](https://wordpress.org/plugins/woo-order-export-lite/) are
  read with its default column labels (`Order Date`, `SKU`, `Item Name`, `Quantity (- Refund)`,
  `Item Cost`). As a stock file, the product export (`SKU`, `Name`, `Stock`) and the Analytics stock
  report work. The Analytics orders report is refused: it has no quantity per product.
- **Amazon.** Sales: the All Orders, order and FBA fulfilled-shipments reports (`purchase-date`,
  `sku`, `quantity`, `quantity-purchased` or `quantity-shipped`). Their `item-price` is read as the
  total for the line and divided by the quantity. Stock: Active or All Listings (`seller-sku`,
  `quantity`) and FBA Manage Inventory (fulfilled-by-Amazon plus merchant-fulfilled quantity).
  Upload the `.txt` file as downloaded.
- **Formats.** UTF-8, UTF-16 or Windows-1252; comma, semicolon or tab separated; dates such as
  `2024-03-31`, `31/03/2024`, `03/31/2024` or `31 Mar 2024` (one style per file; a numeric file
  where day and month cannot be told apart is refused); prices such as `£1,234.50` or `1.234,50`.
  Export Excel files as CSV.
- **Left out, and reported on the page:** cancelled, refunded, voided, failed or payment-pending orders; negative quantities
  (returns are not subtracted from sales); prices, if the file mixes currencies; stock rows that
  match no product. Partially refunded orders are counted in full.
- Uploads are used only to answer the request and are never written to the registry or database.
  Temporary spooling of large files by the web server is deleted with the request.

The column names come from Shopify's export, the
[WooCommerce](https://github.com/woocommerce/woocommerce) and
[plugin](https://plugins.svn.wordpress.org/woo-order-export-lite/trunk/) source code, and Amazon's
[report documentation](https://developer-docs.amazon.com/sp-api/docs/report-type-values-order).
The tests use made-up files with those headers, not exports from a real shop. Renamed or translated
columns will not be recognised.

## How it works

![Architecture. Training: UCI Online Retail II lines become weekly demand per product; LightGBM quantile models are trained and calibrated, then scored on a 12-week holdout. Every candidate is recorded in the registry and the champion is replaced only if the candidate wins. A drift check compares recent demand using the champion and records its result. Serving: an uploaded sales and stock CSV goes to FastAPI, which forecasts with the champion model; reorder rules then produce the list shown on the dashboard and downloadable as CSV.](docs/architecture.svg)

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

## Results

Rolling-origin backtest on 4,699 products: 10 origins four weeks apart (training cut-offs
2011-01-31 to 2011-10-10), retrained at each one on past data only, scored on the following 1 to 8
weeks (232,032 forecasts). Both baselines get P10/P90 ranges built from their own past errors, so
they are compared on equal terms. Full numbers, per horizon and per fold:
[`docs/backtest.json`](docs/backtest.json).

| Method | Pinball loss | WAPE | Inside P10 to P90 (target 80%) | Below P10 / above P90 (target 10% each) |
|---|---|---|---|---|
| **ShelfSignal** | **0.173** | **49.2%** | 78.7% | 8.4% / 13.0% |
| ShelfSignal before range calibration | 0.170 | 48.9% | 70.2% | 18.3% / 11.5% |
| 4-week moving average | 0.209 | 57.4% | 80.2% | 9.2% / 10.6% |
| Last week repeated | 0.268 | 75.0% | 79.6% | 9.6% / 10.8% |

Pinball loss is the mean over P10, P50 and P90, divided by total units sold. Lower is better for
pinball and WAPE.

**Where it wins:** lower pinball loss and WAPE than both baselines in all 10 folds and at all 8
horizons (pinball 17% below the moving average overall).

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
  is the side that causes stockouts. The simple baselines' ranges are slightly closer to target.

## Retraining and operations

| What | How |
|---|---|
| Manual | `uv run shelfsignal retrain`, or `POST /api/retrain` with `Authorization: Bearer $SHELFSIGNAL_ADMIN_TOKEN` (disabled when the token is unset) |
| Scheduled | set `SHELFSIGNAL_RETRAIN_HOURS` (off by default) |
| Drift | `uv run shelfsignal drift`, or `POST /api/drift` with the same admin token |
| Model and history | `GET /api/model` |

The web process retrains on the bundled 300-product sample; one such retrain peaked at about
180 MB of memory on a Windows laptop. See [`.env.example`](.env.example).

## Reproduce the model

Download [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (about 45 MB),
unzip it, then:

```bash
uv run shelfsignal prepare path/to/online_retail_II.xlsx   # weekly demand and demo sample
uv run shelfsignal backtest                                # slow: retrains 10 times
uv run shelfsignal train                                   # rebuilds the shipped model
```

## Development

```bash
uv run ruff check . && uv run ruff format --check .
uv run pytest
```

CI runs those, builds the Docker image and smoke-tests it under a 512 MB memory limit.
[`render.yaml`](render.yaml) is a Render blueprint; the server has not been deployed (the live demo
is a static copy). The Pages workflow builds the demo with `uv run python scripts/build_demo.py _site`.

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

## Data and licence

Demo data and model are derived from **Online Retail II** by Daqing Chen, [UCI Machine Learning
Repository](https://doi.org/10.24432/C5CG6D), licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: non-product lines and cancelled
sales removed, aggregated to weekly totals per product; the committed sample keeps 300 products.

Code is [MIT licensed](LICENSE). The interface fonts, Bricolage Grotesque and Instrument
Sans (from the `@fontsource-variable` packages), are under the SIL Open Font License; the licences are
[beside the font files](src/shelfsignal/static/fonts).
