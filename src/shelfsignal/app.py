"""HTTP API and static dashboard. Uploaded files are never kept after the request."""

import asyncio
import json
import logging
import os
import secrets
import threading
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .data import (
    MAX_UPLOAD_BYTES,
    UploadError,
    load_sales_csv,
    load_stock_csv,
    load_weekly,
    to_weekly,
)
from .registry import Registry
from .service import reorder_list

PACKAGE = Path(__file__).parent
DEMO_DATA = PACKAGE / "assets" / "demo_weekly.csv.gz"
MAX_BODY = 2 * MAX_UPLOAD_BYTES + 64 * 1024  # two files plus multipart framing
log = logging.getLogger("shelfsignal")
SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; object-src 'none'; base-uri 'none'; "
        "form-action 'self'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(), geolocation=(), microphone=()",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Resource-Policy": "same-origin",
}


def create_app(home: str | Path | None = None) -> FastAPI:
    registry = Registry(Path(home or os.getenv("SHELFSIGNAL_HOME", "var")))
    training = threading.Lock()
    computing = threading.Lock()  # one forecast at a time keeps memory flat on a small host

    @lru_cache(maxsize=1)
    def demo_data():
        return load_weekly(DEMO_DATA)

    @lru_cache(maxsize=1)
    def champion(version):
        return registry.champion()

    @lru_cache(maxsize=8)  # lead_days comes from the URL, so the cache is bounded
    def demo_json(version, lead_days):
        with computing:
            reply = reorder_list(demo_data(), champion(version), lead_days)
        return json.dumps(reply, ensure_ascii=False, allow_nan=False, separators=(",", ":"))

    def current():
        loaded = champion(registry.champion_version())
        if loaded is None:
            raise HTTPException(503, "No model is available. Run `shelfsignal train`.")
        return loaded

    def retrain_once() -> dict:
        if not training.acquire(blocking=False):
            raise HTTPException(409, "A retrain is already running.")
        try:
            result = registry.retrain(demo_data())
            registry.check_drift(demo_data())
            return result
        finally:
            training.release()

    def require_admin(authorization: str) -> None:
        token = os.getenv("SHELFSIGNAL_ADMIN_TOKEN", "")
        if not token:
            raise HTTPException(403, "Admin actions over HTTP are disabled.")
        if not secrets.compare_digest(authorization.encode(), f"Bearer {token}".encode()):
            raise HTTPException(401, "Invalid token.")

    @asynccontextmanager
    async def lifespan(_app):
        hours = float(os.getenv("SHELFSIGNAL_RETRAIN_HOURS", "0") or 0)

        async def schedule():
            while True:
                await asyncio.sleep(hours * 3600)
                try:
                    log.info("scheduled retrain: %s", await asyncio.to_thread(retrain_once))
                except Exception:  # keep the schedule alive
                    log.exception("scheduled retrain failed")

        task = asyncio.create_task(schedule()) if hours > 0 else None
        yield
        if task:
            task.cancel()

    # the built-in docs pages load scripts from a public CDN; /openapi.json stays
    app = FastAPI(
        title="ShelfSignal", version="0.1.0", lifespan=lifespan, docs_url=None, redoc_url=None
    )

    def refuse(request: Request) -> JSONResponse | None:
        if request.method == "POST":
            # uvicorn enforces a declared Content-Length; refuse bodies that do not declare one
            length = request.headers.get("content-length", "")
            if "chunked" in request.headers.get("transfer-encoding", "") or (
                length and not length.isdigit()
            ):
                return JSONResponse({"detail": "Content-Length is required."}, 411)
            if length and int(length) > MAX_BODY:
                limit = MAX_UPLOAD_BYTES // 1024 // 1024
                return JSONResponse({"detail": f"Upload is larger than {limit} MB."}, 413)
        return None

    app.add_middleware(GZipMiddleware, minimum_size=1000)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        response = refuse(request) or await call_next(request)
        response.headers.update(SECURITY_HEADERS)
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"  # replies hold the shop's figures
        return response

    @app.exception_handler(UploadError)
    async def bad_upload(_request, exc):
        return JSONResponse({"detail": str(exc)}, 422)

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(PACKAGE / "static" / "index.html")

    @app.get("/api/health")
    def health():
        return {"status": "ok", "model": registry.champion_version()}

    @app.get("/api/demo")
    def demo(lead_days: float = Query(14, ge=1, le=49)):
        current()  # 503 without a model
        body = demo_json(registry.champion_version(), lead_days)
        return Response(body, media_type="application/json")

    @app.post("/api/forecast")
    def forecast(
        sales: UploadFile = File(...),
        stock: UploadFile | None = File(None),
        lead_days: float = Form(14, ge=1, le=49),
    ):
        champion_model = current()
        with computing:
            weekly = to_weekly(load_sales_csv(sales.file.read(MAX_UPLOAD_BYTES + 1)))
            levels = None
            if stock is not None and stock.filename:
                levels = load_stock_csv(stock.file.read(MAX_UPLOAD_BYTES + 1))
            return reorder_list(weekly, champion_model, lead_days, levels)

    @app.get("/api/model")
    def model_info():
        _, meta = current()
        return {
            "champion": meta,
            "history": registry.history(),
            "drift": registry.last_drift(),
        }

    @app.post("/api/drift")
    def drift(authorization: str = Header("")):
        require_admin(authorization)
        current()
        with computing:
            return registry.check_drift(demo_data())

    @app.post("/api/retrain")
    def retrain(authorization: str = Header("")):
        require_admin(authorization)
        return retrain_once()

    app.mount("/static", StaticFiles(directory=PACKAGE / "static"), name="static")
    return app
