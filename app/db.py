import psycopg
from pgvector import Vector
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app.config import settings


def connect() -> psycopg.Connection:
    if not settings.database_url:
        raise RuntimeError("DATABASE_URL is not configured.")
    return psycopg.connect(settings.database_url, autocommit=True, row_factory=dict_row)


def start_event(gmail_message_id: str) -> dict | None:
    """Claim a message. Returns None when it is already handled or in progress."""
    with connect() as conn:
        return conn.execute(
            """
            insert into events (gmail_message_id) values (%s)
            on conflict (gmail_message_id) do update
              set attempts = events.attempts + 1, status = 'processing', error = null
              where events.status = 'failed'
            returning id, attempts
            """,
            (gmail_message_id,),
        ).fetchone()


def finish_event(event_id: int, status: str, result: dict) -> None:
    with connect() as conn:
        conn.execute(
            "update events set status = %s, result = %s, processed_at = now() where id = %s",
            (status, Jsonb(result), event_id),
        )


def fail_event(event_id: int, error: str) -> None:
    with connect() as conn:
        conn.execute(
            "update events set status = 'failed', error = %s where id = %s",
            (error, event_id),
        )


def upsert_ticket(gmail_thread_id: str, customer_email: str, subject: str) -> int:
    with connect() as conn:
        row = conn.execute(
            """
            insert into tickets (gmail_thread_id, customer_email, subject)
            values (%s, %s, %s)
            on conflict (gmail_thread_id) do update set updated_at = now()
            returning id
            """,
            (gmail_thread_id, customer_email, subject),
        ).fetchone()
        return row["id"]


def update_ticket(
    ticket_id: int, status: str, category: str | None = None, proposed_action: str | None = None
) -> None:
    with connect() as conn:
        conn.execute(
            """
            update tickets
            set status = %s, category = coalesce(%s, category),
                proposed_action = %s, updated_at = now()
            where id = %s
            """,
            (status, category, proposed_action, ticket_id),
        )


def save_message(
    ticket_id: int, gmail_message_id: str, direction: str, from_address: str, body: str
) -> None:
    with connect() as conn:
        conn.execute(
            """
            insert into messages (ticket_id, gmail_message_id, direction, from_address, body)
            values (%s, %s, %s, %s, %s)
            on conflict (gmail_message_id) do nothing
            """,
            (ticket_id, gmail_message_id, direction, from_address, body),
        )


def list_sections() -> list[str]:
    with connect() as conn:
        rows = conn.execute("select distinct section from knowledge_base order by section").fetchall()
        return [row["section"] for row in rows]


def get_section(section: str) -> list[dict]:
    with connect() as conn:
        return conn.execute(
            "select title, content from knowledge_base where section = %s order by id",
            (section,),
        ).fetchall()


def list_events(limit: int = 100) -> list[dict]:
    with connect() as conn:
        return conn.execute("select * from events order by id desc limit %s", (limit,)).fetchall()


def list_tickets(limit: int = 100) -> list[dict]:
    with connect() as conn:
        return conn.execute(
            "select * from tickets order by updated_at desc limit %s", (limit,)
        ).fetchall()


def list_messages(ticket_id: int) -> list[dict]:
    with connect() as conn:
        return conn.execute(
            "select * from messages where ticket_id = %s order by id", (ticket_id,)
        ).fetchall()


def list_knowledge_base() -> list[dict]:
    with connect() as conn:
        return conn.execute("select * from knowledge_base order by section, id").fetchall()


def update_knowledge_base_entry(entry_id: int, title: str, content: str) -> dict | None:
    with connect() as conn:
        return conn.execute(
            """
            update knowledge_base set title = %s, content = %s, updated_at = now()
            where id = %s returning *
            """,
            (title, content, entry_id),
        ).fetchone()


def update_knowledge_base_embedding(entry_id: int, embedding: list[float]) -> None:
    """Persist a pgvector embedding for an existing knowledge_base row."""
    vector_literal = str(Vector(embedding))
    with connect() as conn:
        conn.execute(
            "update knowledge_base set embedding = %s::vector, updated_at = now() where id = %s",
            (vector_literal, entry_id),
        )


def search_knowledge_base(query_embedding: list[float], limit: int = 4) -> list[dict]:
    """Perform cosine-similarity semantic search over embedded knowledge_base entries."""
    vector_literal = str(Vector(query_embedding))
    with connect() as conn:
        return conn.execute(
            """
            select id, section, title, content,
                   1 - (embedding <=> %s::vector) as similarity
            from knowledge_base
            where embedding is not null
            order by embedding <=> %s::vector
            limit %s
            """,
            (vector_literal, vector_literal, limit),
        ).fetchall()


def takeover_ticket(ticket_id: int) -> tuple[dict | None, list[str]]:
    """Mark an open/failed ticket for human takeover and resolve pending failed events."""
    with connect() as conn:
        ticket = conn.execute(
            """
            update tickets
            set status = 'escalated',
                proposed_action = coalesce(proposed_action, 'human-takeover'),
                updated_at = now()
            where id = %s
            returning *
            """,
            (ticket_id,),
        ).fetchone()
        if ticket is None:
            return None, []
        rows = conn.execute(
            "select gmail_message_id from messages where ticket_id = %s and direction = 'in'",
            (ticket_id,),
        ).fetchall()
        message_ids = [row["gmail_message_id"] for row in rows]
        if message_ids:
            conn.execute(
                """
                update events
                set status = 'skipped',
                    error = null,
                    result = %s,
                    processed_at = now()
                where gmail_message_id = any(%s)
                  and status in ('failed', 'processing')
                """,
                (Jsonb({"reason": "human takeover"}), message_ids),
            )
        return ticket, message_ids
