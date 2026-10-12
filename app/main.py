import logging
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

import psycopg
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app import db
from app.ai.quota import QuotaExhaustedError
from app.ai.rag import embed_text
from app.config import settings
from app.gmail import ESCALATED_LABEL, PROCESSED_LABEL, Gmail
from app.poller import poll_once

logger = logging.getLogger(__name__)


def _is_production() -> bool:
    return bool(os.getenv("RENDER")) or os.getenv("ENVIRONMENT", "").strip().lower() == "production"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if _is_production():
        if not settings.dashboard_password.strip():
            raise RuntimeError("DASHBOARD_PASSWORD must be non-empty in production mode.")
        if len(settings.dashboard_password) < 12:
            logger.warning("DASHBOARD_PASSWORD is shorter than 12 characters; use a stronger password in production.")
    yield


app = FastAPI(title="AI customer support", lifespan=lifespan)
security = HTTPBasic(auto_error=False)


@app.exception_handler(psycopg.Error)
def handle_database_error(_request: Request, exc: psycopg.Error) -> JSONResponse:
    logger.warning("Database error: %s", type(exc).__name__)
    return JSONResponse(
        status_code=503,
        content={"detail": "Database is unavailable or paused. Check DATABASE_URL or unpause Supabase."},
    )


@app.exception_handler(RuntimeError)
def handle_runtime_error(_request: Request, exc: RuntimeError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc)})


def require_login(credentials: HTTPBasicCredentials | None = Depends(security)) -> None:
    valid = (
        credentials is not None
        and settings.dashboard_password != ""
        and secrets.compare_digest(credentials.username.encode(), settings.dashboard_username.encode())
        and secrets.compare_digest(credentials.password.encode(), settings.dashboard_password.encode())
    )
    if not valid:
        raise HTTPException(status_code=401, detail="Wrong username or password")


class EntryUpdate(BaseModel):
    title: str
    content: str


api = APIRouter(prefix="/api", dependencies=[Depends(require_login)])


@api.get("/login")
def login() -> dict:
    return {"ok": True}


@api.get("/events")
def events() -> list[dict]:
    return db.list_events()


@api.get("/tickets")
def tickets() -> list[dict]:
    return db.list_tickets()


@api.get("/tickets/{ticket_id}/messages")
def ticket_messages(ticket_id: int) -> list[dict]:
    return db.list_messages(ticket_id)


@api.post("/tickets/{ticket_id}/takeover")
def takeover(ticket_id: int) -> dict:
    ticket, message_ids = db.takeover_ticket(ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail="Ticket not found")
    if message_ids:
        try:
            gmail = Gmail()
            for message_id in message_ids:
                gmail.add_label(message_id, ESCALATED_LABEL)
                gmail.add_label(message_id, PROCESSED_LABEL)
        except Exception as error:
            logger.warning("Ticket %s escalated in DB, Gmail label skipped: %s", ticket_id, error)
    return ticket


@api.get("/knowledge-base")
def knowledge_base() -> list[dict]:
    return db.list_knowledge_base()


@api.put("/knowledge-base/{entry_id}")
def update_entry(entry_id: int, update: EntryUpdate) -> dict:
    entry = db.update_knowledge_base_entry(entry_id, update.title, update.content)
    if entry is None:
        raise HTTPException(status_code=404, detail="Entry not found")
    if settings.google_api_key:
        try:
            vec = embed_text(f"{entry['section']}: {update.title}\n\n{update.content}")
            db.update_knowledge_base_embedding(entry_id, vec)
        except Exception as error:
            logger.warning("KB entry %s updated, embedding refresh skipped: %s", entry_id, error)
    return entry


@api.post("/poll")
def poll() -> dict:
    try:
        return {"messages": poll_once()}
    except QuotaExhaustedError as error:
        raise HTTPException(status_code=429, detail=str(error))
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error))


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


app.include_router(api)

# The built dashboard. Mounted last, so the API routes above take precedence.
dashboard = Path(__file__).resolve().parent.parent / "dashboard" / "dist"
if dashboard.exists():
    app.mount("/", StaticFiles(directory=dashboard, html=True), name="dashboard")
