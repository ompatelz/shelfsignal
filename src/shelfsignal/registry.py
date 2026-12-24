"""Versioned model registry (SQLite + model files), promotion gate and drift check."""

import json
import shutil
import sqlite3
import uuid
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np

from . import model
from .data import Weekly

SEED_MODEL = Path(__file__).parent / "assets" / "model"
HOLDOUT_WEEKS = 12
MIN_IMPROVEMENT = 0.005  # a candidate must cut pinball loss by 0.5% to replace the champion


def week_of_year(weekly: Weekly) -> np.ndarray:
    return weekly.weeks.isocalendar().week.to_numpy(dtype=float)


def save_model(folder: Path, boosters, meta: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for quantile, booster in zip(model.QUANTILES, boosters, strict=True):
        text = booster.model_to_string()
        (folder / f"q{int(quantile * 100)}.txt").write_text(text, encoding="utf-8", newline="\n")
    (folder / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def load_model(folder: Path):
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    boosters = [
        lgb.Booster(model_str=(folder / f"q{int(q * 100)}.txt").read_text(encoding="utf-8"))
        for q in model.QUANTILES
    ]
    return boosters, meta


def psi(qty: np.ndarray, split: int, recent: int = model.MAX_H) -> float:
    """Population stability index of weekly demand: the 26 weeks before `split` vs the last 8.

    Both windows come from the same data and the same products, so only time differs.
    """
    before = qty[:, max(0, split - 26) : split]
    active = before.sum(axis=1) > 0
    reference = np.log1p(before[active]).ravel()
    values = np.log1p(qty[active, -recent:]).ravel()
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, 11))[1:-1])

    def share(x):
        counts = np.bincount(np.searchsorted(edges, x, "right"), minlength=len(edges) + 1)
        return np.clip(counts / max(counts.sum(), 1), 1e-4, None)

    expected, actual = share(reference), share(values)
    return float(((actual - expected) * np.log(actual / expected)).sum())


class Registry:
    def __init__(self, home: Path):
        self.home = Path(home)
        self.home.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.execute(
                "create table if not exists models (version text primary key, created text, "
                "promoted integer, reason text, meta text)"
            )
            db.execute("create table if not exists drift (checked text, result text)")
            if not db.execute("select 1 from models").fetchone() and SEED_MODEL.exists():
                meta = json.loads((SEED_MODEL / "meta.json").read_text(encoding="utf-8"))
                shutil.copytree(SEED_MODEL, self.home / meta["version"], dirs_exist_ok=True)
                self._insert(db, meta, True, "shipped with the application")
            db.commit()

    def _db(self):
        return closing(sqlite3.connect(self.home / "registry.db", timeout=30))

    @staticmethod
    def _insert(db, meta, promoted, reason):
        db.execute(
            "insert or ignore into models values (?, ?, ?, ?, ?)",
            (meta["version"], meta["created"], int(promoted), reason, json.dumps(meta)),
        )

    def champion_version(self) -> str | None:
        with self._db() as db:
            row = db.execute(
                "select version from models where promoted = 1 order by rowid desc limit 1"
            ).fetchone()
        return row[0] if row else None

    def champion(self):
        version = self.champion_version()
        return load_model(self.home / version) if version else None

    def history(self, limit: int = 20) -> list[dict]:
        with self._db() as db:
            rows = db.execute(
                "select version, created, promoted, reason, meta from models "
                "order by rowid desc limit ?",
                (limit,),
            ).fetchall()
        return [
            {
                "version": v,
                "created": c,
                "promoted": bool(p),
                "reason": r,
                "holdout": json.loads(m).get("holdout"),
            }
            for v, c, p, r, m in rows
        ]

    def retrain(self, weekly: Weekly, rounds: int = 300) -> dict:
        """Train on all but the last 12 weeks; promote only if it wins on those 12 weeks.

        The promoted artifact is exactly the one that was scored (no refit afterwards).
        """
        qty, woy = weekly.qty, week_of_year(weekly)
        train_end = qty.shape[1] - 1 - HOLDOUT_WEEKS
        if train_end < 2 * model.MIN_HISTORY:
            raise ValueError("Need at least 28 weeks of history to retrain.")
        origins = range(train_end, qty.shape[1] - model.MAX_H)
        boosters, errors = model.train(qty, woy, train_end, rounds)
        offsets = model.calibrate(qty, woy, train_end, rounds)
        scores = model.evaluate(boosters, errors, qty, woy, origins, offsets)
        created = datetime.now(UTC)
        meta = {
            "version": created.strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6],
            "created": created.isoformat(timespec="seconds"),
            "train_end": str(weekly.weeks[train_end].date()),
            "data_end": str(weekly.weeks[-1].date()),
            "products": len(weekly.skus),
            "holdout": scores,
            "calibration": offsets,
        }
        candidate = scores["model"]["pinball"]
        champion = self.champion()
        if champion is None:
            bar = scores["moving_avg"]["pinball"]
            promoted = candidate < bar
            reason = f"first model: pinball {candidate:.4f} vs moving average {bar:.4f}"
        else:
            # if the champion was trained on some of these weeks, that only favours the champion
            boosters_now, meta_now = champion
            current = model.evaluate(
                boosters_now, errors, qty, woy, origins, meta_now.get("calibration")
            )["model"]["pinball"]
            promoted = candidate < current * (1 - MIN_IMPROVEMENT)
            reason = f"pinball {candidate:.4f} vs champion {current:.4f} on the same holdout"
        save_model(self.home / meta["version"], boosters, meta)
        with self._db() as db:
            self._insert(db, meta, promoted, reason)
            db.commit()
        return {"version": meta["version"], "promoted": promoted, "reason": reason}

    def check_drift(self, weekly: Weekly) -> dict:
        """PSI of the last 8 weeks of demand, and interval coverage over those weeks."""
        champion = self.champion()
        if champion is None:
            raise ValueError("No champion model yet.")
        boosters, meta = champion
        qty = weekly.qty
        origin = qty.shape[1] - 1 - model.MAX_H
        data = model.dataset(qty, week_of_year(weekly), [origin])
        quantiles = model.predict_units(
            boosters, data["X"], data["h"], data["scale"], meta.get("calibration")
        )
        coverage = model.score(data["y"], quantiles, quantiles[:, 1])["coverage_10_90"]
        # reference: the data as it looked when the champion was trained
        split = int((weekly.weeks <= meta["train_end"]).sum())
        shift = psi(qty, min(split or len(weekly.weeks), qty.shape[1] - model.MAX_H))
        reasons = []
        if shift > 0.2:
            reasons.append(f"demand distribution shifted (PSI {shift:.2f} > 0.20)")
        if not 0.7 <= coverage <= 0.9:
            reasons.append(f"10-90 interval covered {coverage:.0%}, expected 70-90%")
        result = {
            "checked": datetime.now(UTC).isoformat(timespec="seconds"),
            "model": meta["version"],
            "psi": round(shift, 4),
            "coverage_10_90": round(coverage, 4),
            "drift": bool(reasons),
            "reasons": reasons,
        }
        with self._db() as db:
            db.execute("insert into drift values (?, ?)", (result["checked"], json.dumps(result)))
            db.commit()
        return result

    def last_drift(self) -> dict | None:
        with self._db() as db:
            row = db.execute("select result from drift order by rowid desc limit 1").fetchone()
        return json.loads(row[0]) if row else None
