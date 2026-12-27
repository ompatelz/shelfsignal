# Guide

## Upload and download

Drag your file onto the page (or click to choose it), or use curl:

```bash
curl -F sales=@src/shelfsignal/static/example-sales.csv -F lead_days=14 \
  http://127.0.0.1:8000/api/forecast
```

The page's **Download reorder list (CSV)** button saves every forecast product, with assumed stock
marked as such. Cells that a spreadsheet would run as formulas are prefixed with `'`, and cells containing
`;` or tabs are quoted so that they cannot split into new cells.

## Your files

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
  list is at the top of [`data.py`](../src/shelfsignal/data.py). There is no manual column mapping: if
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

## Retraining and operations

| What | How |
|---|---|
| Manual | `uv run shelfsignal retrain`, or `POST /api/retrain` with `Authorization: Bearer $SHELFSIGNAL_ADMIN_TOKEN` (disabled when the token is unset) |
| Scheduled | set `SHELFSIGNAL_RETRAIN_HOURS` (off by default) |
| Drift | `uv run shelfsignal drift`, or `POST /api/drift` with the same admin token |
| Model and history | `GET /api/model` |

The web process retrains on the bundled 300-product sample; one such retrain peaked at about
180 MB of memory on a Windows laptop. See [`.env.example`](../.env.example).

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
[`render.yaml`](../render.yaml) is a Render blueprint; the server has not been deployed (the live demo
is a static copy). The Pages workflow builds the demo with `uv run python scripts/build_demo.py _site`.

## The live demo

A static site built by GitHub Actions ([`scripts/build_demo.py`](../scripts/build_demo.py)). The demo
catalogue is replies recorded from the app. A file you choose there is processed by this repository's
own import, LightGBM model and reorder code, run in your browser with [Pyodide](https://pyodide.org/).
It is not uploaded: there is no server to receive it, and the page's Content-Security-Policy allows
connections only to the site itself and the pinned Pyodide release on jsdelivr. The LightGBM wheel is
checked against a fixed hash; the Pyodide runtime is trusted as served by jsdelivr.
