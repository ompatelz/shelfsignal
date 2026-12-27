"""Quantile forecasts of cumulative demand over the next 1..8 weeks, plus baselines.

One LightGBM model per quantile, pooled across products. Targets are divided by each product's
recent demand level so that one model serves slow and fast sellers (and uploaded catalogues).
The horizon is a feature, so cumulative quantiles are forecast directly: daily or weekly
quantiles cannot be added up.
"""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

QUANTILES = (0.1, 0.5, 0.9)
HORIZONS = range(1, 9)
MAX_H = max(HORIZONS)
MIN_HISTORY = 8
CALIBRATION_LAGS = (8, 12, 16)  # weeks before the cut-off; all 8 target weeks are observed by then
SES_ALPHA = 0.25  # fixed, never tuned on test weeks
BASELINES = ("naive", "moving_avg", "median8", "exp_smoothing")
FEATURES = [
    "h", "log_scale", "last1", "mean4", "mean13", "mean26", "std13", "active13", "age",
    "week_of_year", "last_year", "market4", "market_last_year",
]  # fmt: skip


def load_model(folder: Path):
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    boosters = [
        lgb.Booster(model_str=(folder / f"q{int(q * 100)}.txt").read_text(encoding="utf-8"))
        for q in QUANTILES
    ]
    return boosters, meta


def eligible(qty: np.ndarray, t: int) -> np.ndarray:
    """Products with enough history and a sale in the last 13 weeks, as of week index t."""
    if t + 1 < MIN_HISTORY:
        return np.zeros(len(qty), dtype=bool)
    first = np.argmax(qty > 0, axis=1)
    return (t - first + 1 >= MIN_HISTORY) & (qty[:, max(0, t - 12) : t + 1].sum(axis=1) > 0)


def smoothed_level(past: np.ndarray) -> np.ndarray:
    """Simple exponential smoothing of weekly sales, starting at each product's first sale."""
    first = np.argmax(past > 0, axis=1)
    level = past[np.arange(len(past)), first]
    for week in range(past.shape[1]):
        level = np.where(week > first, level + SES_ALPHA * (past[:, week] - level), level)
    return level


def features(qty: np.ndarray, week_of_year: np.ndarray, t: int, h: int):
    """Features for every eligible product at origin t. Uses only weeks <= t.

    Returns (row indices, X, scale, baseline points) where points has one forecast of the h-week
    total per name in BASELINES.
    """
    rows = np.flatnonzero(eligible(qty, t))
    past = qty[rows, : t + 1]
    age = t + 1 - np.argmax(qty[rows] > 0, axis=1)
    scale = past[:, -26:].sum(axis=1) / np.minimum(age, 26) + 1.0

    def mean(n):
        return past[:, -n:].mean(axis=1)

    market = qty[:, : t + 1].sum(axis=0)
    last_year = np.full(len(rows), np.nan)
    market_last_year = np.nan
    if t - 51 > 0:  # the same h weeks one year earlier
        window = slice(t - 51, t - 51 + h)
        last_year = past[:, window].sum(axis=1) / (h * scale)
        market_last_year = market[window].mean() / (market[max(0, t - 77) : t - 51].mean() + 1)
    n = len(rows)
    X = np.column_stack(
        [
            np.full(n, h),
            np.log(scale),
            past[:, -1] / scale,
            mean(4) / scale,
            mean(13) / scale,
            mean(26) / scale,
            past[:, -13:].std(axis=1) / scale,
            (past[:, -13:] > 0).mean(axis=1),
            np.minimum(age, 104),
            np.full(n, week_of_year[t]),
            last_year,
            np.full(n, market[-4:].mean() / (market[-26:].mean() + 1)),
            np.full(n, market_last_year),
        ]
    )
    points = {
        "naive": past[:, -1] * h,
        "moving_avg": mean(4) * h,
        "median8": np.median(past[:, -8:], axis=1) * h,
        "exp_smoothing": smoothed_level(past) * h,
    }
    return rows, X, scale, points


def dataset(qty: np.ndarray, week_of_year: np.ndarray, origins):
    """Stack (features, actual h-week totals) for every origin and every horizon that fits."""
    parts = {k: [] for k in ("X", "y", "h", "scale", *BASELINES)}
    for t in origins:
        for h in HORIZONS:
            if t + h >= qty.shape[1]:
                break
            rows, X, scale, points = features(qty, week_of_year, t, h)
            parts["X"].append(X)
            parts["y"].append(qty[rows, t + 1 : t + h + 1].sum(axis=1))
            parts["h"].append(np.full(len(rows), h))
            parts["scale"].append(scale)
            for name, value in points.items():
                parts[name].append(value)
    if not parts["y"]:
        raise ValueError("Not enough history to build any training or evaluation rows.")
    return {k: np.concatenate(v) for k, v in parts.items()}


def train(qty, week_of_year, train_end: int, rounds: int = 300, max_rows: int = 300_000):
    """Fit on weeks <= train_end only.

    Returns (boosters, baseline error quantiles). The baselines get the same chance as the model:
    their P10/P90 come from their own past errors, per horizon, on the same training rows.
    """
    seen = qty[:, : train_end + 1]
    data = dataset(seen, week_of_year, range(MIN_HISTORY - 1, train_end))
    level = data["h"] * data["scale"]
    errors = {}
    for name in BASELINES:
        relative = (data["y"] - data[name]) / level
        errors[name] = np.array(
            [
                np.quantile(relative[data["h"] == h], QUANTILES)
                if (data["h"] == h).any()
                else np.zeros(len(QUANTILES))
                for h in HORIZONS
            ]
        )
    n = len(level)
    keep = np.random.default_rng(0).choice(n, min(n, max_rows), replace=False)
    # weight = level makes the loss on the ratio equal the pinball loss in units
    matrix = lgb.Dataset(
        data["X"][keep],
        (data["y"] / level)[keep],
        weight=level[keep] / level[keep].mean(),
        feature_name=FEATURES,
        free_raw_data=False,
    )
    boosters = [
        lgb.train(
            {
                "objective": "quantile",
                "alpha": q,
                "learning_rate": 0.05,
                "num_leaves": 31,
                "min_data_in_leaf": 100,
                "seed": 0,
                "deterministic": True,
                "force_row_wise": True,
                "num_threads": 4,
                "verbose": -1,
            },
            matrix,
            num_boost_round=rounds,
        )
        for q in QUANTILES
    ]
    return boosters, errors


def predict_units(boosters, X, h, scale, offsets=None) -> np.ndarray:
    """Quantiles of h-week demand in units, shape (rows, 3), non-crossing and non-negative.

    offsets, from `interval_offsets`, shifts P10 and P90. The three are re-sorted afterwards, so
    P50 changes only if a shifted bound crosses it.
    """
    ratios = np.column_stack([b.predict(X) for b in boosters])
    ratios = np.sort(np.maximum(ratios, 0), axis=1)
    if offsets is not None:
        ratios[:, [0, 2]] += np.asarray(offsets)[np.asarray(h).astype(int) - 1]
        ratios = np.sort(np.maximum(ratios, 0), axis=1)
    return ratios * (np.asarray(h) * scale)[:, None]


def interval_offsets(past: list) -> list:
    """Conformal correction of the range, from out-of-sample forecasts whose actuals are known.

    past holds (actual, horizon, h * scale, uncalibrated quantiles) per earlier origin. For each
    horizon: the 10% and 90% points of the errors of P10 and P90, in units of h * scale.
    """
    if not past:
        return [[0.0, 0.0]] * MAX_H
    y, h, level, q = (np.concatenate(part) for part in zip(*past, strict=True))
    errors = (y[:, None] - q) / level[:, None]
    return [
        [float(np.quantile(errors[h == k, i], QUANTILES[i])) for i in (0, 2)]
        if (h == k).any()
        else [0.0, 0.0]
        for k in HORIZONS
    ]


def out_of_sample(boosters, qty, week_of_year, origin: int) -> tuple:
    data = dataset(qty, week_of_year, [origin])
    level = data["h"] * data["scale"]
    return data["y"], data["h"], level, predict_units(boosters, data["X"], data["h"], data["scale"])


def calibrate(qty, week_of_year, train_end: int, rounds: int = 300) -> list:
    """Offsets for a model trained up to train_end, using only weeks <= train_end."""
    seen = qty[:, : train_end + 1]
    past = []
    for lag in CALIBRATION_LAGS:
        origin = train_end - lag
        if origin >= 2 * MIN_HISTORY:
            boosters, _ = train(seen, week_of_year, origin, rounds)
            past.append(out_of_sample(boosters, seen, week_of_year, origin))
    return interval_offsets(past)


def forecast(boosters, qty, week_of_year, offsets=None):
    """Forecast from the latest week. Returns (row indices, array[rows, 8 horizons, 3])."""
    t = qty.shape[1] - 1
    rows = np.flatnonzero(eligible(qty, t))
    out = np.zeros((len(rows), MAX_H, len(QUANTILES)))
    for i, h in enumerate(HORIZONS):
        if not len(rows):
            break
        _, X, scale, _ = features(qty, week_of_year, t, h)
        out[:, i] = predict_units(boosters, X, np.full(len(rows), h), scale, offsets)
    # cumulative demand cannot shrink as the window grows
    return rows, np.maximum.accumulate(out, axis=1)


def score(y: np.ndarray, quantiles: np.ndarray, point: np.ndarray) -> dict:
    """Pinball losses and WAPE, both as a fraction of total actual units; 10-90 coverage."""
    total = max(y.sum(), 1.0)
    pinball = {}
    for i, q in enumerate(QUANTILES):
        diff = y - quantiles[:, i]
        pinball[f"p{int(q * 100)}"] = float(np.maximum(q * diff, (q - 1) * diff).sum() / total)
    return {
        "pinball": float(np.mean(list(pinball.values()))),
        "pinball_by_quantile": pinball,
        "wape": float(np.abs(y - point).sum() / total),
        "coverage_10_90": float(((y >= quantiles[:, 0]) & (y <= quantiles[:, 2])).mean()),
        "below_p10": float((y < quantiles[:, 0]).mean()),
        "above_p90": float((y > quantiles[:, 2]).mean()),
        "rows": int(len(y)),
    }


def predictions(boosters, errors, qty, week_of_year, origins, offsets=None):
    """Actuals and every method's quantiles and point forecast at the given origins."""
    data = dataset(qty, week_of_year, origins)
    level = data["h"] * data["scale"]
    model = predict_units(boosters, data["X"], data["h"], data["scale"], offsets)
    methods = {"model": (model, model[:, 1])}
    for name, table in errors.items():
        offsets = table[data["h"].astype(int) - 1] * level[:, None]
        methods[name] = (np.maximum(data[name][:, None] + offsets, 0), data[name])
    return data["y"], data["h"], methods


def evaluate(boosters, errors, qty, week_of_year, origins, offsets=None) -> dict:
    y, _, methods = predictions(boosters, errors, qty, week_of_year, origins, offsets)
    return {name: score(y, q, p) for name, (q, p) in methods.items()}


def backtest(qty, week_of_year, folds: int = 10, step: int = 4, rounds: int = 300, log=print):
    """Rolling origin: retrain at each origin on the past only, score the following 8 weeks.

    The range of each fold is calibrated on the models of earlier origins (CALIBRATION_LAGS, which
    are multiples of step), exactly as `calibrate` does for the shipped model.
    """
    last = qty.shape[1] - 1 - MAX_H
    first = last - step * (folds - 1)
    earliest = first - max(CALIBRATION_LAGS)
    pooled, per_fold, past = [], [], {}
    for origin in range(earliest, last + 1, step):
        if origin < 2 * MIN_HISTORY:
            continue
        boosters, errors = train(qty, week_of_year, origin, rounds)
        past[origin] = out_of_sample(boosters, qty, week_of_year, origin)
        if origin < first:
            log(f"origin {origin}: calibration only")
            continue
        offsets = interval_offsets(
            [past[o] for lag in CALIBRATION_LAGS if (o := origin - lag) in past]
        )
        y, h, methods = predictions(boosters, errors, qty, week_of_year, [origin], offsets)
        raw = past[origin][3]
        methods["model_uncalibrated"] = (raw, raw[:, 1])
        pooled.append((y, h, methods))
        fold = {name: score(y, q, p) for name, (q, p) in methods.items()}
        per_fold.append({"origin_index": origin, "methods": fold})
        log(
            f"origin {origin}: "
            + "  ".join(f"{n} pinball={s['pinball']:.3f}" for n, s in fold.items())
        )
    if not pooled:
        raise ValueError("Not enough history to backtest.")
    y = np.concatenate([p[0] for p in pooled])
    h = np.concatenate([p[1] for p in pooled])
    overall, by_horizon = {}, {}
    for name in pooled[0][2]:
        q = np.concatenate([p[2][name][0] for p in pooled])
        point = np.concatenate([p[2][name][1] for p in pooled])
        overall[name] = score(y, q, point)
        by_horizon[name] = {int(k): score(y[h == k], q[h == k], point[h == k]) for k in HORIZONS}
    return {"overall": overall, "by_horizon": by_horizon, "folds": per_fold}
