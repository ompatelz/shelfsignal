"""Glue between data, model and inventory: build the reorder list shown to the user."""

from datetime import timedelta

import numpy as np
import pandas as pd

from . import inventory, model
from .data import UploadError, Weekly
from .registry import week_of_year

MAX_ITEMS = 500


def reorder_list(
    weekly: Weekly, champion, lead_days: float, stock: pd.DataFrame | None = None
) -> dict:
    boosters, meta = champion
    offsets = meta.get("calibration")
    rows, quantiles = model.forecast(boosters, weekly.qty, week_of_year(weekly), offsets)
    if not len(rows):
        raise UploadError(
            f"No product has {model.MIN_HISTORY}+ weeks of history and a sale in the last 13 weeks."
        )
    skus = [weekly.skus[r] for r in rows]
    assumed = inventory.assumed_stock(skus, weekly.qty[rows, -8:].mean(axis=1))
    items = []
    for i, (row, sku) in enumerate(zip(rows, skus, strict=True)):
        known = stock is not None and sku in stock.index
        on_hand = float(stock.at[sku, "on_hand"]) if known else float(assumed[i])
        days = lead_days
        if known and "lead_time_days" in stock.columns:
            days = float(stock.at[sku, "lead_time_days"])
        price = float(np.nan_to_num(weekly.price[row]))
        items.append(
            {
                "sku": sku,
                "description": weekly.description[row],
                "price": round(price, 2),
                "on_hand": on_hand,
                "stock_assumed": not known,
                "lead_time_days": days,
                "history": weekly.qty[row, -26:].round(1).tolist(),
                "forecast": quantiles[i].round(1).tolist(),  # cumulative P10, P50, P90, weeks 1-8
                **inventory.plan(quantiles[i], on_hand, days, price),
            }
        )
    items.sort(key=lambda x: (inventory.ORDER[x["status"]], -x["revenue_at_risk"]))
    # data covers up to the end of the last full week
    as_of = weekly.weeks[-1].date() + timedelta(days=6)
    return {
        "as_of": str(as_of),
        "lead_time_days": lead_days,
        "products": len(items),
        "skipped_products": len(weekly.skus) - len(items),
        "urgent": sum(x["status"] == "urgent" for x in items),
        "reorder": sum(x["status"] == "reorder" for x in items),
        "revenue_at_risk": round(sum(x["revenue_at_risk"] for x in items), 2),
        "assumed_stock_count": sum(x["stock_assumed"] for x in items),
        "items": items[:MAX_ITEMS],
    }
