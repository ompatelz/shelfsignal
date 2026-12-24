"""Turn cumulative demand quantiles and stock on hand into a reorder list."""

import math
import zlib

import numpy as np

# Swanson's rule: a three-point approximation of an expectation from P10, P50, P90
WEIGHTS = np.array([0.3, 0.4, 0.3])
ORDER = {"urgent": 0, "reorder": 1, "ok": 2}


def weeks_until_empty(cumulative: np.ndarray, stock: float) -> float | None:
    """When cumulative demand reaches stock, interpolating inside the week. None if not in 8."""
    if stock <= 0:
        return 0.0
    previous = 0.0
    for week, demand in enumerate(cumulative):
        if demand >= stock:
            return week + (stock - previous) / (demand - previous)
        previous = demand
    return None


def assumed_stock(skus: list[str], weekly_rate: np.ndarray) -> np.ndarray:
    """Stand-in stock levels (0.5 to 6 weeks of cover), stable per SKU. Not real data."""
    cover = np.array([0.5 + (zlib.crc32(s.encode()) % 1000) / 1000 * 5.5 for s in skus])
    return np.round(cover * weekly_rate)


def plan(quantiles: np.ndarray, on_hand: float, lead_days: float, price: float) -> dict:
    """quantiles[h-1] = (P10, P50, P90) of demand over the next h weeks.

    The protection window is the lead time plus one week until the next review. Stock already on
    order is not modelled.
    """
    lead_weeks = max(1, math.ceil(lead_days / 7))
    window = min(lead_weeks + 1, len(quantiles))
    demand = quantiles[window - 1]
    lost = float(np.maximum(demand - on_hand, 0) @ WEIGHTS)
    likely = weeks_until_empty(quantiles[:, 1], on_hand)
    early = weeks_until_empty(quantiles[:, 2], on_hand)
    if likely is not None and likely * 7 <= lead_days:
        status = "urgent"
    elif demand[2] > on_hand:
        status = "reorder"
    else:
        status = "ok"
    return {
        "status": status,
        "days_left": None if likely is None else int(likely * 7),
        "days_left_early": None if early is None else int(early * 7),
        "order_qty": int(math.ceil(max(demand[2] - on_hand, 0))),
        "revenue_at_risk": round(lost * price, 2),
        "window_weeks": window,
        "demand_p10": round(float(demand[0]), 1),
        "demand_p50": round(float(demand[1]), 1),
        "demand_p90": round(float(demand[2]), 1),
    }
