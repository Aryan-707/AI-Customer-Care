# Deployment & Modification Notes

This repository faithfully reconstructs Dave Ebbelaar's **Datalumina AI Customer Support Automation** project from the [official documentation](https://learn.datalumina.com/docs/customer-support-automation), with only the minimal modifications required for:

1. **Zero-cost AI inference** via Google AI Studio's free Gemini Developer API tier (`₹0` budget).
2. **Free public deployment** on Render Free Docker Web Service + Supabase Free PostgreSQL.

Every deviation from the original tutorial is documented below.

---

## Deviation Log

### 1. AI Provider Replacement (Anthropic Claude -> Google Gemini Free Tier)
1. **Original behaviour:** Used `"pydantic-ai-slim[anthropic]"`, `ANTHROPIC_API_KEY`, `anthropic:claude-haiku-5-5` (classifier), and `anthropic:claude-sonnet-5-5` (support agent).
2. **Modified behaviour:** Uses `"pydantic-ai-slim[google]"`, `GOOGLE_API_KEY`, `google:gemini-3.1-flash-lite` (classifier), and `google:gemini-3.8-flash` (support agent). Added `enforce_free_google_model` in `app/config.py` to reject non-`google:` providers (such as `anthropic:`, `openai:`, `google-cloud:`, `gateway/`) and paid-only Gemini models.
3. **Reason for the modification:** Mandatory zero-cost AI API requirement (`₹0` budget, no paid API credits, no Vertex AI billing, no Pydantic AI Gateway). Both `gemini-3.1-flash-lite` and `gemini-3.8-flash` were verified on Google AI Studio's official pricing and model docs as Free Tier models supporting structured outputs and function calling.
4. **Files changed:** `pyproject.toml`, `uv.lock`, `.env.example`, `app/config.py`, `app/ai/classifier.py`, `app/ai/agent.py`.

### 2. Deferred Model Check & Credential-less Boot Safety
1. **Original behaviour:** `Settings` required non-empty `google_client_id`, `google_client_secret`, `google_refresh_token`, and `database_url` at import time, and `Agent(...)` resolved the provider API key immediately upon module import.
2. **Modified behaviour:** `Settings` initializes credential strings with `""` defaults while preserving all field names; `app/db.py` and `app/gmail.py` raise clear `RuntimeError` messages when called unconfigured; `classifier` and `support_agent` pass `defer_model_check=True` to `Agent(...)`.
3. **Reason for the modification:** Allows FastAPI (`/health`), static dashboard serving, and unit tests to run cleanly before external credentials are supplied, while preventing unconfigured runtime calls to Gmail, Postgres, or Gemini.
4. **Files changed:** `app/config.py`, `app/db.py`, `app/gmail.py`, `app/ai/classifier.py`, `app/ai/agent.py`.

### 3. Free-Tier Quota Exhaustion (HTTP 429) Protection & Human Takeover
1. **Original behaviour:** Unhandled provider exceptions triggered up to `MAX_ATTEMPTS = 3` and then applied Gmail's `ai-processed` label, stopping future retries; the dashboard `EventsPage` had no `/api/poll` error alert banner; `TicketsPage` had no manual takeover action.
2. **Modified behaviour:** Added `app/ai/quota.py` (`QuotaExhaustedError`, `run_with_quota_guard`) which:
   - Fails fast on daily/hard quota limits (`ModelQuotaExceededError`) without sleeping or retrying.
   - Applies bounded exponential retry/backoff (max 2 retries, capped at 15s) only for transient per-minute 429 rate limits (`ModelRateLimitError`).
   - Preserves the incoming email in Gmail (never adds `ai-processed`), keeps the ticket in `open` state, records the quota message in `events`, never sends a partial automated reply, and halts `poll_once()` early.
   - Surfaces HTTP `429` from `POST /api/poll` to `EventsPage` and adds `POST /api/tickets/{ticket_id}/takeover` + a `"Take over"` button on `open` tickets in `TicketsPage` (with `db.takeover_ticket`).
3. **Reason for the modification:** Satisfies the zero-cost 429/quota-exhaustion policy—no silent paid fallback, no incomplete AI replies, preserved processing state, clear retry-later messaging, and safe human takeover.
4. **Files changed:** `app/ai/quota.py`, `app/ai/classifier.py`, `app/ai/agent.py`, `app/pipeline.py`, `app/poller.py`, `app/db.py`, `app/main.py`, `dashboard/src/lib/api.ts`, `dashboard/src/pages/events.tsx`, `dashboard/src/pages/tickets.tsx`.

### 4. Render Free Docker Deployment (`$PORT` Binding, Public Security & Manual Poll Mode)
1. **Original behaviour:** Deployed to a Hostinger VPS using `docker-compose.yml` with two always-on containers (`api` bound to `127.0.0.1:8080` accessed via SSH tunnel, and `poller` running continuously). `app/main.py` returned 401 when `DASHBOARD_PASSWORD` was empty, without blocking startup.
2. **Modified behaviour:**
   - Updated `Dockerfile` `CMD` to `["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}"]` so local `docker-compose.yml` keeps port `8080` while Render injects its `$PORT` (default `10000`).
   - Added startup lifespan check in `app/main.py` refusing to boot when `RENDER` or `ENVIRONMENT=production` is set and `DASHBOARD_PASSWORD` is empty, plus sanitized `psycopg.Error` / `RuntimeError` HTTP 503 handlers and UI error alerts in `events.tsx`, `tickets.tsx`, and `knowledge-base.tsx` so database pauses never leak connection strings.
   - Added `render.yaml` Blueprint for a Render Free Docker Web Service (`plan: free`, `runtime: docker`, `healthCheckPath: /health`) running the FastAPI service + static React dashboard.
   - Preserved `app/poller.py` and `docker-compose.yml` intact for local use or any always-on VPS, while relying on the original `POST /api/poll` (`Check inbox now` button) on Render Free.
3. **Reason for the modification:** Render Free web services expose a public HTTPS URL, expect `$PORT`, and spin down after 15 minutes of inactivity (making continuous background polling unreliable on the free web plan), while Supabase Free projects pause after 7 days of inactivity.
4. **Files changed:** `Dockerfile`, `.dockerignore`, `app/main.py`, `render.yaml`, `dashboard/src/pages/tickets.tsx`, `dashboard/src/pages/knowledge-base.tsx`.

### 5. Local Automated Verification Suite
1. **Original behaviour:** Verification relied on manual CLI checks (`playground/try_pipeline.py`, `evals/run_evals.py`).
2. **Modified behaviour:** Added `pytest` to `--dev` dependencies (`pythonpath = ["."]` in `pyproject.toml`) and created `tests/test_pipeline.py` to test configuration validation, Gemini model profile/schema compatibility, knowledge-base parsing, deterministic rules, guards, quota handling, HTTP Basic auth, and mocked pipeline/eval runs.
3. **Reason for the modification:** Allows thorough verification of every component locally before external credentials are supplied, while omitting test dependencies from production Docker builds (`uv sync --no-dev`).
4. **Files changed:** `pyproject.toml`, `uv.lock`, `tests/test_pipeline.py`, `.dockerignore`.

---

## Free-Tier Operational Limitations

1. **Google AI Studio Gemini Free Tier:**
   - Subject to RPM / TPM / RPD limits; exceeding limits triggers HTTP 429 (`QuotaExhaustedError`), pausing AI replies until quota resets or a human clicks **Take over** in the dashboard.
   - **Data Privacy:** On the free tier, Google may use submitted prompts and responses to improve its products (per [Gemini API Terms](https://ai.google.dev/gemini-api/docs/pricing)). Use **only a separate demo Gmail account and synthetic emails**—never real customer PII or confidential company emails.
2. **Render Free Web Service:**
   - Sleeps after ~15 minutes with no incoming HTTP traffic (cold start ~30–60s on next visit).
   - Runs only the web service (`api` + built React SPA). Trigger Gmail checks manually via the dashboard's **Check inbox now** button (`POST /api/poll`).
3. **Supabase Free PostgreSQL:**
   - Free projects pause after 7 days of database inactivity; opening the dashboard or triggering `/api/poll` keeps activity alive, or unpause in the Supabase dashboard before use.
4. **Gmail OAuth Testing Mode:**
   - Refresh tokens issued by an OAuth consent screen in **Testing** mode expire after **7 days** (`invalid_grant`). Re-run `uv run python scripts/get_refresh_token.py` locally and update `GOOGLE_REFRESH_TOKEN` in `.env` and Render environment variables.
