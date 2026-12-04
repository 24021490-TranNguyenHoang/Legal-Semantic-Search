"""Same-origin FastAPI and web server for the local Hybrid v6 demo."""
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Thread
from time import monotonic
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .backend import DemoError, Service
from .query import classify
from .workers import DeadlineExceeded, LOAD_TIMEOUT_S, SEARCH_TIMEOUT_S, WorkerError, Workers


WEB = Path(__file__).with_name("web")
Mode = Literal["bm25", "dense", "hybrid", "hybrid_rerank"]


class SearchRequest(BaseModel):
    mode: Mode
    query: str = Field(max_length=1000)
    top_k: int = Field(default=10, ge=1, le=20)
    prefer_conditions: bool = False


def create_app(service_factory=Service):
    workers = Workers(service_factory)

    def warm(modes):
        for mode in modes:
            try:
                workers.request(mode, "load", (mode,), monotonic() + LOAD_TIMEOUT_S)
            except (DeadlineExceeded, DemoError, WorkerError):
                logging.getLogger(__name__).info("Could not preload %s", mode, exc_info=True)

    @asynccontextmanager
    async def lifespan(app):
        if os.environ.get("VTLS_PRELOAD") == "1":
            Thread(target=warm, args=(("bm25",),), daemon=True).start()
            models = tuple(mode for mode in ("hybrid", "hybrid_rerank")
                           if workers.initial["modes"][mode]["phase"] != "disabled")
            if models:
                Thread(target=warm, args=(models,), daemon=True).start()
        yield
        workers.close()

    app = FastAPI(title="Legal Semantic Search · v6 demo", lifespan=lifespan)
    app.mount("/assets", StaticFiles(directory=WEB), name="assets")

    @app.middleware("http")
    async def identify(request: Request, call_next):
        request.state.started = monotonic()
        request.state.request_id = uuid4().hex
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(WEB / "index.html")

    @app.get("/api/status")
    def status():
        return workers.status()

    @app.get("/healthz")
    def live():
        return {"alive": True, **{key: workers.initial[key] for key in
                                    ("demo_build", "profile", "dataset_version", "index_version")}}

    @app.get("/api/ready")
    def ready(mode: Mode | None = None):
        current = workers.status()
        modes = current["modes"]
        required = (mode,) if mode else tuple(key for key, value in modes.items() if value["phase"] != "disabled")
        available = all(modes[name]["phase"] == "ready" for name in required)
        return JSONResponse({**current, "ready": available, "checked_modes": required}, status_code=200 if available else 503)

    @app.post("/api/load/{mode}")
    def load(mode: Mode):
        try:
            workers.request(mode, "load", (mode,), monotonic() + LOAD_TIMEOUT_S)
        except DeadlineExceeded as exc:
            raise HTTPException(504, detail={"mode": mode, "message": "Hết thời hạn nạp chế độ."}) from exc
        except DemoError as exc:
            raise HTTPException(503, detail={"mode":mode,"message":str(exc)}) from exc
        except WorkerError as exc:
            raise HTTPException(500, detail={"mode": mode, "message": "Lỗi nội bộ khi nạp chế độ."}) from exc
        return workers.status()

    @app.post("/api/search")
    def search(payload: SearchRequest, request: Request):
        normalized, decision, message = classify(payload.query)
        if decision != "search":
            return {"mode":payload.mode,"state":decision,"message":message,"results":[]}
        deadline = request.state.started + SEARCH_TIMEOUT_S
        try:
            args = (payload.mode, normalized, payload.top_k)
            if payload.prefer_conditions and payload.mode in ("hybrid", "hybrid_rerank"):
                args += (True,)
            result = workers.request(payload.mode, "search", args, deadline)
        except DeadlineExceeded as exc:
            raise HTTPException(504, detail={"mode": payload.mode, "code": "SEARCH_TIMEOUT",
                "request_id": request.state.request_id, "message": "Tra cứu đã vượt thời hạn 30 giây."}) from exc
        except DemoError as exc:
            raise HTTPException(503, detail={"mode":payload.mode,"message":str(exc)}) from exc
        except Exception as exc:
            logging.getLogger(__name__).exception("Live %s query failed", payload.mode)
            raise HTTPException(500, detail={"mode":payload.mode,"message":"Lỗi nội bộ khi tra cứu."}) from exc
        result["state"] = "results" if result["results"] else "no_hits"
        return result

    @app.get("/api/records/{record_id}")
    def detail(record_id: str):
        try:
            return workers.request("bm25", "detail", (record_id,), monotonic() + LOAD_TIMEOUT_S)
        except KeyError as exc:
            raise HTTPException(404, detail={"message":"Record ID không có trong dataset v6."}) from exc
        except DemoError as exc:
            raise HTTPException(409, detail={"message":str(exc)}) from exc
        except DeadlineExceeded as exc:
            raise HTTPException(504, detail={"message":"Hết thời hạn mở căn cứ."}) from exc
        except WorkerError as exc:
            raise HTTPException(500, detail={"message":"Lỗi nội bộ khi mở căn cứ."}) from exc

    return app


app = create_app()
