"""HTTP API. Run with ``guardrails-ko serve``.

The server keeps no request text: it logs decisions and types only.
"""

from __future__ import annotations

import hmac
import logging
import os
from collections import Counter
from collections.abc import Mapping
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from . import __version__
from .guard import KoreanGuard

logger = logging.getLogger("guardrails_ko.server")

MAX_CHARS = 50_000
MAX_BATCH = 100


class CheckRequest(BaseModel):
    text: str = Field(max_length=MAX_CHARS)
    direction: Literal["input", "output"] = "input"


class BatchRequest(BaseModel):
    texts: list[Annotated[str, Field(max_length=MAX_CHARS)]] = Field(max_length=MAX_BATCH)
    direction: Literal["input", "output"] = "input"


def create_app(guards: Mapping[str, KoreanGuard] | None = None, *, api_key: str | None = None) -> FastAPI:
    """Build the application.

    Args:
        guards: Guards for ``"input"`` and ``"output"``; presets by default.
        api_key: If set, requests must send it as a bearer token. Falls back to
            the ``GUARDRAILS_KO_API_KEY`` environment variable.
    """
    active = {
        "input": KoreanGuard.for_input(mask_style="label"),
        "output": KoreanGuard.for_output(),
        **(guards or {}),
    }
    key = api_key if api_key is not None else os.environ.get("GUARDRAILS_KO_API_KEY", "")
    decisions: Counter[tuple[str, str]] = Counter()
    detections: Counter[tuple[str, str]] = Counter()

    def authorise(authorization: Annotated[str | None, Header()] = None) -> None:
        if key and not hmac.compare_digest((authorization or "").encode(), f"Bearer {key}".encode()):
            raise HTTPException(401, "invalid or missing API key", {"WWW-Authenticate": "Bearer"})

    def run(text: str, direction: str) -> dict[str, Any]:
        result = active[direction].check(text)
        decisions[direction, result.action.name.lower()] += 1
        detections.update((f.detector, f.type) for f in result.findings)
        logger.info("%s %s %s", direction, result.action.name, sorted({f.type for f in result.findings}))
        return {"text": result.text, **result.to_dict()}

    # Interactive docs would answer without the key, so they go when one is set.
    docs: dict[str, Any] = {"docs_url": None, "redoc_url": None, "openapi_url": None} if key else {}
    app = FastAPI(title="guardrails-ko", version=__version__, **docs)

    @app.exception_handler(RequestValidationError)
    def invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        # The default handler echoes the submitted value, which may be personal.
        errors = [{"loc": e["loc"], "type": e["type"], "msg": e["msg"]} for e in exc.errors()]
        return JSONResponse({"detail": errors}, 422)

    # Plain functions: FastAPI runs them in a thread pool, off the event loop.
    @app.post("/v1/check", dependencies=[Depends(authorise)])
    def check(request: CheckRequest) -> dict[str, Any]:
        return run(request.text, request.direction)

    @app.post("/v1/check/batch", dependencies=[Depends(authorise)])
    def check_batch(request: BatchRequest) -> dict[str, Any]:
        return {"results": [run(t, request.direction) for t in request.texts]}

    @app.get("/healthz")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/metrics", response_class=PlainTextResponse, dependencies=[Depends(authorise)])
    def metrics() -> str:
        lines = ["# TYPE guardrails_ko_decisions_total counter"]
        lines += [
            f'guardrails_ko_decisions_total{{direction="{d}",action="{a}"}} {n}'
            for (d, a), n in sorted(decisions.items())
        ]
        lines.append("# TYPE guardrails_ko_findings_total counter")
        lines += [
            f'guardrails_ko_findings_total{{detector="{d}",type="{t}"}} {n}' for (d, t), n in sorted(detections.items())
        ]
        return "\n".join(lines) + "\n"

    return app
