"""ASGI app for the health companion API.

CORS allows the local frontend at ``http://localhost:3000``. Storage is
created on startup. History failures become HTTP errors; a missing
prediction or profile is 404, and a duplicate prediction is 409.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

from backend.routes.feedback import router as feedback_router
from backend.routes.health import router as health_router
from storage.history import HistoryStoreError, init_db

_LOCAL_ORIGIN = "http://localhost:3000"


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Create the SQLite tables before the first request."""
    init_db()
    yield


app = FastAPI(title="Agentic Health Companion", lifespan=_lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[_LOCAL_ORIGIN],
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)
app.include_router(health_router)
app.include_router(feedback_router)


@app.exception_handler(HistoryStoreError)
async def history_error(_request: Request, exc: HistoryStoreError) -> JSONResponse:
    """Map storage failures onto status codes a client can branch on."""
    message = str(exc)
    if message.startswith("No prediction") or message.startswith("No user profile"):
        status_code = 404
    elif "already exists" in message:
        status_code = 409
    else:
        status_code = 400
    return JSONResponse(status_code=status_code, content={"detail": message})
