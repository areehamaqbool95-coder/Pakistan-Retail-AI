"""FastAPI backend - native ASGI `app`, no Mangum adapter needed on Vercel's
Python runtime. Single shared service layer: every route reads from the
same lazily-built, process-cached MultiAgentOrchestrator (src/task3_agents)
so the pipeline/RAG index is never rebuilt or written to disk on a request
path (see src/task1_analytics.run_pipeline(write_outputs=...)).

Deployment note: since requirements.txt lists `fastapi`, Vercel auto-detects
this project as a FastAPI "framework preset" - in that mode the app handles
every request and file-based /api rewrites are NOT used (an earlier vercel.json
rewrite rule conflicted with this and caused every request to receive the
literal path "/api/index.py" instead of its real path - see
docs/VERIFICATION.md). `public/index.html` is served automatically by
Vercel's platform/CDN layer with no app code involved; `/outputs/*` is
explicitly mounted below so it works identically locally and on Vercel.
"""

from __future__ import annotations

import sys
import threading
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import BASE_DIR, IS_SERVERLESS, OUTPUT_DIR, RAG_BACKEND, RAG_TOP_K_MAX
from src.revenue import apply_filters, group_net_by, revenue_summary
from src.schemas import ALLOWED_CITIES, ALLOWED_STATUSES

PUBLIC_DIR = BASE_DIR / "public"

app = FastAPI(title="Pakistan Retail AI", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# Serves prebuilt chart PNGs / classified CSV at /outputs/* identically
# locally and on Vercel (Vercel promotes StaticFiles mounts to its CDN).
if OUTPUT_DIR.exists():
    app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")

_state_lock = threading.Lock()
_orchestrator = None
_init_error: str | None = None
_init_started_at: float | None = None


def get_orchestrator():
    global _orchestrator, _init_error, _init_started_at
    if _orchestrator is not None:
        return _orchestrator
    with _state_lock:
        if _orchestrator is not None:
            return _orchestrator
        _init_started_at = time.time()
        try:
            from src.task3_agents import MultiAgentOrchestrator

            _orchestrator = MultiAgentOrchestrator(write_outputs=not IS_SERVERLESS)
            _init_error = None
            return _orchestrator
        except Exception as e:  # noqa: BLE001
            _init_error = f"{type(e).__name__}: {e}"
            traceback.print_exc()
            raise


def _error_response(status_code: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": message})


def _log_and_generic_error(
    status_code: int, context: str, exc: Exception
) -> JSONResponse:
    """Logs the real exception server-side only; the client only ever sees a
    generic, non-identifying message. Raw exception text (which can embed
    local filesystem paths, e.g. a FileNotFoundError on a Windows dev
    machine) must never reach the response body."""
    print(f"[{context}] {type(exc).__name__}: {exc}")
    traceback.print_exc()
    return _error_response(status_code, f"{context}. Please try again shortly.")


# ---------------------------------------------------------------- schemas --
class ClassifyRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)


class RagRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=4, ge=1, le=RAG_TOP_K_MAX)


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)


# ------------------------------------------------------------------ health --
@app.get("/api/health")
def health():
    ready = _orchestrator is not None
    if _init_error:
        return JSONResponse(
            status_code=503,
            content={
                "status": "degraded",
                "ready": False,
                "rag_backend": RAG_BACKEND,
                "error": "Initialization failed; see server logs for details.",
            },
        )
    return {
        "status": "ok" if ready else "starting",
        "ready": ready,
        "rag_backend": RAG_BACKEND,
        "serverless": IS_SERVERLESS,
    }


# --------------------------------------------------------------- analytics --
@app.get("/api/analytics")
def get_analytics(
    city: str | None = Query(default=None),
    status: str | None = Query(default=None),
    channel: str | None = Query(default=None),
    product_id: int | None = Query(default=None),
    category: str | None = Query(default=None),
    month: str | None = Query(default=None, description="YYYY-MM"),
):
    try:
        orch = get_orchestrator()
    except Exception as e:  # noqa: BLE001
        return _log_and_generic_error(503, "Analytics engine unavailable", e)

    if city and city not in ALLOWED_CITIES:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown city '{city}'. Valid: {sorted(ALLOWED_CITIES)}",
        )
    if status and status not in ALLOWED_STATUSES:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown status '{status}'. Valid: {sorted(ALLOWED_STATUSES)}",
        )

    base = orch.merged
    if any([city, status, channel, product_id, category, month]):
        filtered = apply_filters(
            base,
            status=status,
            channel=channel,
            city=city,
            product_id=product_id,
            category=category,
            month=month,
        )
        realized_only = status is None
        return {
            "filters": {
                "city": city,
                "status": status,
                "channel": channel,
                "product_id": product_id,
                "category": category,
                "month": month,
            },
            "summary": revenue_summary(filtered, realized_only=realized_only),
            "by_product": group_net_by(
                filtered, "product_name", realized_only=realized_only
            ),
            "by_city": group_net_by(filtered, "city", realized_only=realized_only),
            "by_month": group_net_by(filtered, "month", realized_only=realized_only),
        }

    return orch.analytics


@app.get("/api/complaints")
def get_complaints():
    try:
        orch = get_orchestrator()
    except Exception as e:  # noqa: BLE001
        return _log_and_generic_error(503, "Analytics engine unavailable", e)
    return {
        "category_counts": orch.analytics["reviews"]["category_counts"],
        "needs_review_count": orch.analytics["reviews"]["needs_review_count"],
        "defect_rates": orch.analytics["reviews"]["defect_rates"],
        "defect_reported_order_rates": orch.analytics["reviews"][
            "defect_reported_order_rates"
        ],
    }


# -------------------------------------------------------------- classify --
@app.post("/api/classify")
def classify(req: ClassifyRequest):
    from src.task1_classifier import classify_text

    r = classify_text(req.text)
    return {
        "category": r.category,
        "needs_review": r.needs_review,
        "confidence_level": r.confidence_level,
        "method": r.method,
        "matched_rules": r.matched_rules,
        "candidate_categories": r.candidate_categories,
        "rationale": r.rationale,
    }


# -------------------------------------------------------------------- rag --
@app.post("/api/rag")
def rag(req: RagRequest):
    try:
        orch = get_orchestrator()
    except Exception as e:  # noqa: BLE001
        return _log_and_generic_error(503, "Knowledge engine unavailable", e)
    try:
        return orch.rag.answer(req.query, top_k=req.top_k)
    except Exception as e:  # noqa: BLE001
        return _log_and_generic_error(
            500, "Unexpected error answering the policy question", e
        )


# -------------------------------------------------------------------- ask --
@app.post("/api/ask")
def ask(req: AskRequest):
    try:
        orch = get_orchestrator()
    except Exception as e:  # noqa: BLE001
        return _log_and_generic_error(503, "Multi-agent system unavailable", e)
    try:
        r = orch.handle(req.query)
    except Exception as e:  # noqa: BLE001
        return _log_and_generic_error(500, "Unexpected error processing the request", e)
    return {
        "query": r.query,
        "routed_to": r.routed_to,
        "entities": r.entities,
        "answer": r.answer,
        "citations": r.citations,
        "trace": r.trace,
        "warnings": r.warnings,
    }


# --------------------------------------------------------------- frontend --
@app.get("/")
def serve_index():
    """Local-dev convenience (plain uvicorn has no platform-level static
    serving). On Vercel, Vercel's CDN serves public/index.html directly and
    this route is not reached for '/'."""
    index_path = PUBLIC_DIR / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    raise HTTPException(status_code=404, detail="index.html not found")
