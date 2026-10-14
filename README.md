# AI Customer Support Automation (Harbor & Pine)

Full-stack AI customer support automation system for a fictional e-commerce company (**Harbor & Pine**), reconstructed from Dave Ebbelaar's [Datalumina Customer Support Automation](https://learn.datalumina.com/docs/customer-support-automation) build and configured to run at **₹0 AI inference cost** on Google AI Studio's free Gemini Developer API tier and deploy on **Render Free + Supabase Free**.

> [!IMPORTANT]
> **Portfolio Demo Data Protection:** This application uses the **free tier** of the Google Gemini Developer API, where submitted prompts and responses may be used by Google to improve its products. Always use a **dedicated demo Gmail account** and **synthetic customer-support emails**. Never transmit real customer personal data, private emails, or confidential company information, and never expose `GOOGLE_API_KEY` to frontend JavaScript.

---

## 1. Project Overview

An automated customer-support backend and admin dashboard that reads emails from a Gmail inbox, evaluates safety guards in plain Python, classifies intent with a fast free-tier Gemini model, drafts grounded replies with a tool-calling Gemini agent backed by a PostgreSQL knowledge base, enforces deterministic Python business rules before any email is sent, and escalates complex or ambiguous tickets to humans.

## 2. Business Problem Solved

Small e-commerce teams receive repetitive customer support inquiries (product sizing, missing parts, slow leaks, assembly questions, warranty/return rules). Manual triage wastes hours, while naive LLM auto-responders hallucinate policies, promise unauthorized refunds/shipments, or reply to automated mail loops.

This system follows the principle **"the model proposes, Python decides"**:
- Python guards prevent infinite auto-reply loops.
- An LLM classifier triages language, category, and escalation flags.
- An LLM agent retrieves policies via database tools and returns a structured `AgentReply`.
- Deterministic Python business rules decide whether to reply automatically or escalate with a `proposed_action`.

## 3. Product Functionality

- **Gmail Thread Ingestion & Reply Threading:** Fetches unprocessed inbox messages via Gmail API (`gmail.modify`), preserves `threadId`, `In-Reply-To`, and `References`, and labels handled threads (`ai-processed`, `needs-human`).
- **Deterministic Guards:** Skips self-sent emails, `Auto-Submitted` out-of-office messages, and `Precedence: bulk/list/junk` mail.
- **LangGraph Agent Orchestration (`app/ai/graph.py`):** Compiles a stateful `StateGraph` (`classify` -> conditional `escalate_early` or `retrieve_rag` -> `agent` -> `rules_guardrail`) with deterministic Python business rules and Human-in-the-Loop escalation.
- **LangChain Free Gemini Pipeline (`langchain-google-genai`):**
  - **Classifier (`google:gemini-3.1-flash-lite`):** Uses `ChatPromptTemplate` + `.with_structured_output(Classification)` to classify section, detect customer language, flag always-escalate conditions, and generate a localized acknowledgement.
  - **RAG & Semantic Search (`pgvector` + `google:gemini-embedding-001`):** Generates 768-dim embeddings in PostgreSQL (`knowledge_base.embedding vector(768)` with HNSW cosine index) for semantic retrieval (`embedding <=> query_vector`).
  - **Support Agent (`google:gemini-3.8-flash`):** Uses LangChain `@tool` function calling (`search_knowledge_base`, `list_sections`, `get_section`), `.with_structured_output(AgentReply)`, and an output guardrail loop rejecting empty or AI/RAG-leaking replies.
- **Deterministic Business Rules Engine:** Computes exact next steps (`valve-check`, `ask-details`, `ship-part`, `new-board`, `patch-kit`, `ship-hardware-kit`, `ship-panels`, `full-replacement`, `exchange`, `escalate`) in Python.
- **Zero-Cost Quota Exhaustion Safety:** Bounded retry/backoff on transient HTTP 429 rate limits; fails safely on quota exhaustion without sending partial replies, preserves the email in Gmail and ticket state in PostgreSQL, shows a clear retry-later banner in the UI, and allows human takeover.
- **Admin Dashboard (React + shadcn/ui):** Protected by HTTP Basic Auth; view `events` + trigger **Check inbox now** (`POST /api/poll`), read `tickets` conversations + click **Take over** on open tickets, and edit `knowledge_base` entries live.
- **Golden Evaluation Suite:** 18 realistic multi-language/edge-case test emails evaluated with `pydantic_evals`.

## 4. Architecture Diagram

### Local / Always-On Mode (`docker-compose.yml`)
```text
+-------------+       +-----------------------+       +---------------------+
|  Gmail API  | <---> |  poller (app.poller)  | <---> |  Supabase Postgres  |
|  (OAuth2)   |       +-----------------------+       |  (events, tickets,  |
+-------------+                   |                   |   messages, kb)     |
       ^                          v                   +---------------------+
       |              +-----------------------+                  ^
       |              |   AI Pipeline         |                  |
       +------------> |   (Pydantic AI)       |                  |
                      | - gemini-3.1-flash-lite                  |
                      | - gemini-3.8-flash    |                  |
                      +-----------------------+                  |
                                                                 |
+-------------+       +-----------------------+                  |
| React SPA   | <---> | FastAPI (app.main)    | -----------------+
| (Dashboard) |       | /health, /api/*       |
+-------------+       +-----------------------+
```

### Render Free Deployment Mode (`render.yaml`)
```text
Browser (HTTPS)
   |
   v  (HTTP Basic Auth on /api/*)
Render Free Docker Web Service (FastAPI on 0.0.0.0:$PORT)
   |-- Serves compiled React dashboard (dashboard/dist)
   |-- GET  /health
   |-- POST /api/poll ("Check inbox now" -> poll_once())
   |-- POST /api/tickets/{id}/takeover
   |-- GET/PUT /api/knowledge-base, /api/events, /api/tickets
   |
   +--> Supabase Free PostgreSQL (Session pooler port 5432, RLS enabled)
   +--> Gmail API (OAuth 2.0 Testing Mode refresh token)
   +--> Google AI Studio Gemini Developer API (Free Tier, backend only)
```

## 5. Technology Stack

- **Backend:** Python 3.13, FastAPI, Uvicorn, Pydantic Settings, psycopg (v3), `uv`
- **AI Orchestration & RAG:** LangChain (`langchain-core`, `langchain-google-genai`), LangGraph (`StateGraph`), Google AI Studio Gemini Developer API (`google:gemini-3.1-flash-lite`, `google:gemini-3.8-flash`, `google:gemini-embedding-001`)
- **Database & Vector Store:** PostgreSQL (Supabase Free) + `pgvector` (768-dim HNSW cosine index) with Row Level Security enabled
- **Email Integration:** Gmail API v1 via `google-api-python-client` & `google-auth` (OAuth 2.0)
- **Frontend:** React 19, TypeScript, Vite, Tailwind CSS v4, shadcn/ui (Radix)
- **Evaluations & Testing:** `pydantic-evals`, `pytest`
- **Deployment:** Multi-stage Docker (Node 22 + Python 3.13), Docker Compose, Render Blueprint (`render.yaml`)

## 6. Project Structure

```text
ai-customer-support/
├── app/
│   ├── ai/
│   │   ├── __init__.py
│   │   ├── agent.py          # LangChain tool-calling agent + structured output guardrails
│   │   ├── classifier.py     # LangChain ChatPromptTemplate + structured Classification
│   │   ├── decide.py         # Entrypoint invoking compiled LangGraph workflow
│   │   ├── graph.py          # LangGraph StateGraph orchestration & conditional routing
│   │   ├── quota.py          # Zero-cost 429 rate-limit/quota exhaustion protection
│   │   ├── rag.py            # Gemini embeddings + pgvector semantic search & RAG context
│   │   ├── rules.py          # Deterministic replacement & escalation rules
│   │   └── schemas.py        # Classification, Issue, AgentReply, Decision schemas
│   ├── __init__.py
│   ├── config.py             # Settings & zero-cost free-tier model validation
│   ├── db.py                 # psycopg queries for events, tickets, messages, KB
│   ├── gmail.py              # Gmail API client & thread formatting helpers
│   ├── guards.py             # Self-reply, auto-submitted & bulk mail guards
│   ├── main.py               # FastAPI server, HTTP Basic auth, static SPA mount
│   ├── pipeline.py           # Message processing & event state machine
│   └── poller.py             # poll_once() and polling loop
├── dashboard/                # React + TypeScript + Vite + shadcn/ui dashboard
├── evals/
│   ├── golden_emails.py      # 18 golden evaluation cases
│   └── run_evals.py          # pydantic_evals runner
├── knowledge_base/           # 6 Markdown KB files (20 entries total)
├── playground/
│   └── try_pipeline.py       # CLI script to test decide() directly
├── scripts/
│   ├── get_refresh_token.py  # One-time Gmail OAuth desktop flow
│   ├── gmail_check.py        # Gmail read/reply verification script
│   └── seed_knowledge_base.py# Seeds knowledge_base/*.md into PostgreSQL
├── supabase/migrations/
│   ├── 20261028100000_create_tables.sql
│   └── 20261213100000_add_pgvector_embeddings.sql
├── tests/
│   └── test_pipeline.py      # Offline unit & mocked integration tests
├── .dockerignore
├── .env.example
├── .gitignore
├── DEPLOYMENT_NOTES.md
├── Dockerfile
├── RECONSTRUCTION_CHECKLIST.md
├── docker-compose.yml
├── pyproject.toml
├── render.yaml
└── uv.lock
```

## 7. Local Installation Instructions

Prerequisites: Python 3.13 (or `uv`, which installs 3.13 automatically), Node.js 22+, npm, Docker (optional for container builds).

```bash
cd ai-customer-support

# Install Python dependencies (including dev tools)
uv sync

# Install frontend dependencies and verify build
cd dashboard
npm install
npm run build
cd ..
```

## 8. Environment Configuration

Copy `.env.example` to `.env` (never commit `.env` or `credentials.json`):

```bash
cp .env.example .env
```

Environment variables:

| Variable | Description | Default / Example |
| --- | --- | --- |
| `GOOGLE_CLIENT_ID` | Gmail OAuth Desktop Client ID | *(empty — user supplies)* |
| `GOOGLE_CLIENT_SECRET` | Gmail OAuth Desktop Client Secret | *(empty — user supplies)* |
| `GOOGLE_REFRESH_TOKEN` | Gmail OAuth refresh token (`gmail.modify`) | *(empty — user supplies)* |
| `DATABASE_URL` | Supabase Postgres Session pooler URL (port 5432) | *(empty — user supplies)* |
| `GOOGLE_API_KEY` | Google AI Studio API key (Free Tier, no billing linked) | *(empty — user supplies)* |
| `CLASSIFIER_MODEL` | Classifier model (`google:` free tier only) | `google:gemini-3.1-flash-lite` |
| `AGENT_MODEL` | Main support agent model (`google:` free tier only) | `google:gemini-3.8-flash` |
| `POLL_INTERVAL_SECONDS` | Poller sleep interval in local/VPS mode | `30` (use `600` in prod) |
| `DASHBOARD_USERNAME` | HTTP Basic auth username | `admin` |
| `DASHBOARD_PASSWORD` | HTTP Basic auth password (required in production) | *(empty — set a strong password)* |
| `PYDANTIC_AI_NO_BANNER` | Suppresses Pydantic AI startup banner | `1` |

**Zero-cost safeguard:** `app/config.py` rejects `anthropic:`, `openai:`, `google-cloud:`, `gateway/`, and paid-only Gemini models. Keep billing **unlinked** on your Google AI Studio project to ensure zero charges.

## 9. Database Setup (Supabase Free)

1. Create a free project on [Supabase](https://supabase.com/) named `ai-customer-support`.
2. Apply the SQL migration in `supabase/migrations/20261028100000_create_tables.sql` (either via `supabase db push` after `supabase link --project-ref <ref>`, or by running the SQL in Supabase's SQL Editor).
   - Creates `events`, `tickets`, `messages`, and `knowledge_base` tables with RLS enabled and no public policies.
3. In Supabase **Connect**, copy the **Session pooler** connection string (port `5432`, IPv4 compatible) into `DATABASE_URL` in `.env`.
4. Seed the 20 knowledge-base entries:
   ```bash
   uv run python -m scripts.seed_knowledge_base
   ```

## 10. Gmail OAuth Setup (Demo Account Only)

1. Create a **dedicated demo Gmail account** (never use your personal or company inbox).
2. In Google Cloud Console (logged into the demo account):
   - Create a project (`ai-customer-support`) and enable the **Gmail API**.
   - Configure **Google Auth platform / OAuth consent screen** as **External** in **Testing** mode, and add the demo email under **Test users**.
   - Add scope `https://www.googleapis.com/auth/gmail.modify`.
   - Create a **Desktop app** OAuth client and download the JSON as `credentials.json` in the project root (gitignored).
3. Generate your refresh token locally:
   ```bash
   uv run python scripts/get_refresh_token.py
   ```
   Copy `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, and `GOOGLE_REFRESH_TOKEN` into `.env`.
4. Verify Gmail read/reply access (after sending one test email to the demo inbox):
   ```bash
   uv run python -m scripts.gmail_check
   ```

> [!WARNING]
> **7-Day Token Expiration (Testing Mode):** Google expires OAuth refresh tokens after **7 days** when the consent screen is in Testing mode (`invalid_grant`). When that happens, re-run `uv run python scripts/get_refresh_token.py` and update `GOOGLE_REFRESH_TOKEN` in `.env` and Render.

## 11. Running the Backend

Start the FastAPI API server:
```bash
uv run fastapi dev app/main.py
```
Verify `/health`:
```bash
curl http://127.0.0.1:8000/health
# {"status":"ok"}
```

Start the local background poller in a second terminal (once Gmail & Supabase credentials are set):
```bash
uv run watchfiles "python -m app.poller" app .env
```

## 12. Running the Frontend

In development (proxies `/api/*` to `http://127.0.0.1:8000`):
```bash
cd dashboard
npm run dev
```

For production static serving directly via FastAPI:
```bash
cd dashboard && npm run build && cd ..
uv run uvicorn app.main:app --host 0.0.0.0 --port 8080
```

## 13. Running Tests & the Evaluation Suite

Run offline unit and mocked integration tests (requires no external API keys):
```bash
uv run pytest -v
```

Test a single email interactively against the live database and Gemini free tier (requires `DATABASE_URL` and `GOOGLE_API_KEY`):
```bash
uv run python playground/try_pipeline.py
```

Run the 18-email golden dataset evaluation (requires `DATABASE_URL` and `GOOGLE_API_KEY`):
```bash
uv run python -m evals.run_evals
```

## 14. Local Docker Deployment

With `.env` populated:
```bash
docker compose up -d --build
docker compose ps
```
- `api` binds strictly to `127.0.0.1:8080`.
- `poller` runs `python -m app.poller` as a separate container sharing the same image.

## 15. Render Free Deployment Instructions

The included `render.yaml` Blueprint deploys the FastAPI web service + compiled React dashboard as a **Render Free Docker Web Service** (`plan: free`, `runtime: docker`, `healthCheckPath: /health`).

1. Push this repository to a private GitHub repository (verify `git status` shows no `.env` or `credentials.json`).
2. In Render Dashboard, select **New -> Blueprint** (or **New -> Web Service -> Docker**) and connect the repository.
3. Supply all `sync: false` secrets in Render Environment Variables:
   - `GOOGLE_CLIENT_ID`
   - `GOOGLE_CLIENT_SECRET`
   - `GOOGLE_REFRESH_TOKEN`
   - `DATABASE_URL`
   - `GOOGLE_API_KEY`
   - `DASHBOARD_PASSWORD` *(must be non-empty and strong in production; `ENVIRONMENT=production` enforces this)*
4. After deployment, open `https://<your-service>.onrender.com`, log in with `DASHBOARD_USERNAME` / `DASHBOARD_PASSWORD`, and use the **Check inbox now** button (`POST /api/poll`) on the **Events** tab to trigger Gmail polling on demand.

## 16. Known Free-Tier Limitations

- **Render Free Web Service:** Sleeps after 15 minutes without HTTP traffic (cold start ~30–60s). No separate always-on background poller runs on Render Free; use **Check inbox now** (`POST /api/poll`) for portfolio demos.
- **Google Gemini Free Tier:** Rate-limited (RPM/TPM/RPD). On HTTP 429 / quota exhaustion, AI replies pause without sending incomplete drafts, the email remains preserved, an error banner displays in **Events**, and a human can click **Take over** in **Tickets**. Prompts/outputs may be used by Google under free-tier terms—use synthetic demo data only.
- **Supabase Free Tier:** Database pauses after 7 days of inactivity; unpause from the Supabase dashboard if paused.
- **Gmail OAuth Testing Mode:** Refresh token expires every 7 days (`invalid_grant`) and must be refreshed locally.

## 17. Screenshots

*(Placeholders — capture screenshots after configuring live Gmail, Supabase, and Google AI Studio credentials)*

- `docs/screenshots/login.png` — Dashboard HTTP Basic login screen
- `docs/screenshots/events.png` — Events log & "Check inbox now" trigger
- `docs/screenshots/tickets.png` — Ticket list, thread viewer, `proposed_action`, and human takeover
- `docs/screenshots/knowledge-base.png` — Live Markdown knowledge base editor

## 18. Original Course & Source Attribution

This project is a faithful reconstruction of the **Customer Support Automation** course created by **Dave Ebbelaar** at **Datalumina**:
- Course documentation: https://learn.datalumina.com/docs/customer-support-automation
- Companion YouTube build: https://youtu.be/XzjSx7u9mGw

All original Harbor & Pine scenario content, knowledge-base text, golden email cases, prompts, and architecture belong to their original author/source. No separate open-source license has been added where none was declared in the original documentation. See [DEPLOYMENT_NOTES.md](DEPLOYMENT_NOTES.md) for the exact log of zero-cost Gemini API and Render free-deployment modifications.
