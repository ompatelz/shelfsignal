# ShelfSignal

[![CI](https://github.com/ompatelz/shelfsignal/actions/workflows/ci.yml/badge.svg)](https://github.com/ompatelz/shelfsignal/actions/workflows/ci.yml)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)

Small shops reorder by gut feel, and a single "you will sell 300" forecast hides the risk.
ShelfSignal reads a sales file, forecasts a low, likely and high value (P10, P50, P90) of each
product's demand over the next 1 to 8 weeks, and turns that and your stock on hand into a reorder
list.

**[Open the live demo](https://ompatelz.github.io/shelfsignal/)**: nothing to install. It shows real
sales data with **made-up stock levels** (the dataset has none), and runs your own CSV inside your
browser without uploading it. [Watch a short video](docs/demo.mp4) (MP4, no sound).

[![The first screen: the measured result beside a preview of the urgent products](docs/screenshot.png)](https://ompatelz.github.io/shelfsignal/)

## Results

Rolling-origin backtest on 4,699 products: 232,032 forecasts, each of weeks the model had not seen.

| Method | Pinball loss | WAPE | Inside P10 to P90 (target 80%) |
|---|---|---|---|
| **ShelfSignal** | **0.173** | **49.2%** | 78.7% |
| Exponential smoothing (alpha 0.25) | 0.197 | 53.9% | 80.6% |
| 8-week median | 0.199 | 54.2% | 81.4% |
| 4-week moving average | 0.209 | 57.4% | 80.2% |
| Last week repeated | 0.268 | 75.0% | 79.6% |

Lower is better for pinball loss and WAPE. Against the strongest simple method, exponential
smoothing, pinball loss is **12% lower**. The simple methods were not tuned.
[Details](docs/results.md).

## Three limits

1. **Single products are often far off.** WAPE is 49% overall and 67% one week ahead.
2. **The high estimate runs low.** Demand exceeds P90 13% of the time instead of 10%, the side that
   causes stockouts. The simple methods' ranges are closer to target.
3. **Narrow data.** One UK gift retailer, 2009 to 2011, with no stock levels, promotions or price
   changes. Accuracy on your sales is unknown.

## Run it

Needs [uv](https://docs.astral.sh/uv/) (on Linux, also `libgomp1`). A trained model and a data
sample are included.

```bash
uv sync
uv run shelfsignal serve      # http://127.0.0.1:8000
uv run pytest
```

[Using your own files, retraining and reproducing the model](docs/guide.md).

## How this was built

This project was built with heavy AI assistance (Claude Code), as the commit trailers show.

## Data and licence

Demo data and model are derived from **Online Retail II** by Daqing Chen, [UCI Machine Learning
Repository](https://doi.org/10.24432/C5CG6D), licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: non-product lines and cancelled
sales removed, aggregated to weekly totals per product; the committed sample keeps 300 products.

Code is [MIT licensed](LICENSE). The fonts, Bricolage Grotesque and Instrument Sans, are under the
SIL Open Font License; the licences are [beside the font files](src/shelfsignal/static/fonts).
