from __future__ import annotations

import base64
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import psycopg
import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError
from pydantic_ai import ModelHTTPError, ModelQuotaExceededError, ModelRateLimitError

from app import db
from app.ai.agent import override_agent_llm, validate_reply_guardrail, write_reply
from app.ai.classifier import override_classifier
from app.ai.decide import decide
from app.ai.graph import support_graph
from app.ai.quota import QuotaExhaustedError, run_with_quota_guard
from app.ai.rag import format_rag_context, override_embeddings, retrieve_relevant_entries
from app.ai.rules import resolve_issue
from app.ai.schemas import AgentReply, Classification, Issue
from app.config import Settings, settings
from app.gmail import (
    ESCALATED_LABEL,
    PROCESSED_LABEL,
    format_thread,
    get_body,
    get_headers,
    has_attachments,
    strip_quoted,
)
from app.guards import skip_reason
from app.main import app
from app.poller import poll_once
from evals.golden_emails import GOLDEN_EMAILS
from evals.run_evals import dataset
from scripts.seed_knowledge_base import parse as parse_kb

ROOT = Path(__file__).resolve().parent.parent


def _make_gmail_message(
    msg_id: str = "msg-1",
    thread_id: str = "thread-1",
    sender: str = "Customer <cust@example.com>",
    subject: str = "Help",
    body: str = "Which board for 90 kg?",
    labels: list[str] | None = None,
    extra_headers: dict[str, str] | None = None,
    attachment_name: str = "",
) -> dict:
    headers = [
        {"name": "From", "value": sender},
        {"name": "Subject", "value": subject},
        {"name": "Message-ID", "value": f"<{msg_id}@example.com>"},
    ]
    for k, v in (extra_headers or {}).items():
        headers.append({"name": k, "value": v})
    encoded = base64.urlsafe_b64encode(body.encode()).decode()
    payload: dict = {
        "mimeType": "text/plain",
        "headers": headers,
        "body": {"data": encoded},
    }
    if attachment_name:
        payload = {
            "mimeType": "multipart/mixed",
            "headers": headers,
            "parts": [
                {"mimeType": "text/plain", "body": {"data": encoded}},
                {"mimeType": "application/pdf", "filename": attachment_name, "body": {}},
            ],
        }
    return {
        "id": msg_id,
        "threadId": thread_id,
        "labelIds": labels or ["INBOX"],
        "snippet": body[:50],
        "payload": payload,
    }


def test_zero_cost_config_defaults_and_validation() -> None:
    cfg = Settings(_env_file=None)
    assert cfg.classifier_model == "google:gemini-3.1-flash-lite"
    assert cfg.agent_model == "google:gemini-3.8-flash"
    assert cfg.embedding_model == "google:gemini-embedding-001"
    assert cfg.embedding_dimensions == 768

    for bad_model in [
        "anthropic:claude-haiku-5-5",
        "openai:gpt-4o",
        "google-cloud:gemini-3.8-flash",
        "gateway/google:gemini-3.8-flash",
        "google:gemini-4-carbon",
        "google:gemini-3.1-pro-preview",
    ]:
        with pytest.raises(ValidationError):
            Settings(_env_file=None, classifier_model=bad_model)
        with pytest.raises(ValidationError):
            Settings(_env_file=None, agent_model=bad_model)
        with pytest.raises(ValidationError):
            Settings(_env_file=None, embedding_model=bad_model)


def test_env_example_and_dependencies_include_langchain_langgraph_pgvector() -> None:
    env_example = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "ANTHROPIC_API_KEY" not in env_example
    assert "GOOGLE_API_KEY=" in env_example
    assert "CLASSIFIER_MODEL=google:gemini-3.1-flash-lite" in env_example
    assert "AGENT_MODEL=google:gemini-3.8-flash" in env_example
    assert "EMBEDDING_MODEL=google:gemini-embedding-001" in env_example

    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    for dep in ("langchain-core", "langchain-google-genai", "langgraph", "pgvector"):
        assert dep in pyproject
    assert "anthropic" not in pyproject.lower()


def test_knowledge_base_parses_all_20_entries() -> None:
    counts = {
        p.stem: len(parse_kb(p)) for p in sorted((ROOT / "knowledge_base").glob("*.md"))
    }
    assert counts == {
        "brand-and-tone": 3,
        "escalation-rules": 2,
        "paddle-boards": 5,
        "returns-and-warranty": 3,
        "shelving": 4,
        "shipping": 3,
    }
    assert sum(counts.values()) == 20


def test_golden_emails_count() -> None:
    assert len(GOLDEN_EMAILS) == 18


def test_guards_and_gmail_helpers() -> None:
    own = "support@example.com"
    assert skip_reason(_make_gmail_message(labels=["INBOX", "SENT"]), {}, own) == "sent by us"
    msg_self = _make_gmail_message(sender="Support <support@example.com>")
    assert skip_reason(msg_self, get_headers(msg_self), own) == "from our own address"
    msg_ooo = _make_gmail_message(extra_headers={"Auto-Submitted": "auto-replied"})
    assert skip_reason(msg_ooo, get_headers(msg_ooo), own) == "auto-submitted: auto-replied"
    msg_bulk = _make_gmail_message(extra_headers={"Precedence": "bulk"})
    assert skip_reason(msg_bulk, get_headers(msg_bulk), own) == "bulk or list mail"

    normal = _make_gmail_message(body="Hello!\n> quoted\nOn Mon wrote:\nold")
    assert skip_reason(normal, get_headers(normal), own) is None
    assert strip_quoted(get_body(normal)) == "Hello!"
    assert not has_attachments(normal)
    with_att = _make_gmail_message(attachment_name="photo.pdf")
    assert has_attachments(with_att)

    thread_text = format_thread({"messages": [normal]}, own)
    assert "Subject: Help" in thread_text
    assert "Customer (Customer <cust@example.com>):" in thread_text


def test_rules_deterministic_matrix() -> None:
    assert resolve_issue(Issue(product="paddle-board", problem="missing-accessory")) == "ask-details"
    assert (
        resolve_issue(
            Issue(product="paddle-board", problem="missing-accessory", order_number="112-123")
        )
        == "ship-part"
    )
    assert (
        resolve_issue(Issue(product="paddle-board", problem="slow-leak", valve_checked=False))
        == "valve-check"
    )
    assert (
        resolve_issue(
            Issue(
                product="paddle-board",
                problem="slow-leak",
                valve_checked=True,
                days_since_delivery=12,
                order_number="112-123",
            )
        )
        == "new-board"
    )
    assert (
        resolve_issue(
            Issue(
                product="paddle-board",
                problem="slow-leak",
                valve_checked=True,
                days_since_delivery=45,
                order_number="112-123",
            )
        )
        == "patch-kit"
    )
    assert (
        resolve_issue(Issue(product="paddle-board", problem="seam-split", order_number="112-123"))
        == "escalate"
    )
    assert (
        resolve_issue(
            Issue(
                product="shelving",
                problem="damaged-panels",
                order_number="112-123",
                part_numbers=["HP-S3-04"],
            )
        )
        == "ship-panels"
    )
    assert (
        resolve_issue(
            Issue(
                product="shelving",
                problem="damaged-panels",
                order_number="112-123",
                part_numbers=["HP-S3-01", "HP-S3-02", "HP-S3-04"],
            )
        )
        == "full-replacement"
    )


def _mock_classify(thread: str) -> Classification:
    prompt = thread.lower()
    if "money back" in prompt or "call me" in prompt:
        return Classification(
            section="returns-and-warranty" if "money back" in prompt else "paddle-boards",
            language="English",
            needs_human=True,
            reason="Customer requests refund or phone call.",
            acknowledgement="Hi, thanks for your message. A colleague replies within one business day.\n\nHarbor & Pine support",
        )
    if "wiege" in prompt:
        return Classification(
            section="paddle-boards",
            language="German",
            needs_human=False,
            reason="German rider weight question.",
            acknowledgement="Hallo, vielen Dank für Ihre Nachricht. Ein Kollege meldet sich innerhalb eines Werktags.\n\nHarbor & Pine support",
        )
    if "hp-s3" in prompt:
        return Classification(
            section="shelving",
            language="English",
            needs_human=False,
            reason="Damaged shelving panel.",
            acknowledgement="Hi, thanks for your message. A colleague replies within one business day.\n\nHarbor & Pine support",
        )
    return Classification(
        section="paddle-boards",
        language="English",
        needs_human=False,
        reason="Paddle board inquiry.",
        acknowledgement="Hi, thanks for your message. A colleague replies within one business day.\n\nHarbor & Pine support",
    )


class FakeLangChainAgentModel(BaseChatModel):
    """Fake LangChain BaseChatModel exercising tool calling + structured outputs + guardrail retries."""

    reject_first_reply: bool = False
    structured_attempts: int = 0
    seen_tool_messages: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "fake-gemini-agent"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        has_tool_results = any(isinstance(m, ToolMessage) for m in messages)
        if not has_tool_results:
            ai_msg = AIMessage(
                content="",
                tool_calls=[
                    {"name": "get_section", "args": {"section": "brand-and-tone"}, "id": "call_1"},
                    {"name": "search_knowledge_base", "args": {"query": "board size or shelf"}, "id": "call_2"},
                ],
            )
            return ChatResult(generations=[ChatGeneration(message=ai_msg)])

        self.seen_tool_messages.extend(
            str(m.content) for m in messages if isinstance(m, ToolMessage)
        )
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Tool phase complete."))])

    def bind_tools(self, tools: Any, **kwargs: Any) -> "FakeLangChainAgentModel":
        return self

    def with_structured_output(self, schema: Any, **kwargs: Any) -> RunnableLambda:
        def _produce(messages: list[BaseMessage]) -> AgentReply:
            self.structured_attempts += 1
            if self.reject_first_reply and self.structured_attempts == 1:
                return AgentReply(
                    action="reply",
                    reply="As an AI using RAG and our knowledge base, take the 11' board.",
                    reasoning="test",
                    enough_information=True,
                    promises_an_action=False,
                )

            prompt = "\n".join(str(m.content) for m in messages).lower()
            if "hp-s3" in prompt:
                return AgentReply(
                    action="reply",
                    reply="Hi Anna,\n\nThanks for sending the order number and panel detail.\n\nHarbor & Pine support",
                    reasoning="Used shelving section and semantic search.",
                    enough_information=True,
                    promises_an_action=False,
                    issue=Issue(
                        product="shelving",
                        problem="damaged-panels",
                        order_number="112-4839201-5528341",
                        part_numbers=["HP-S3-04"],
                    ),
                )
            return AgentReply(
                action="reply",
                reply="Hi Tom,\n\nFor 90 kg, take the 11' All-round board.\n\nHarbor & Pine support",
                reasoning="Used paddle-boards sizes entry.",
                enough_information=True,
                promises_an_action=False,
            )

        return RunnableLambda(_produce)


def test_pgvector_rag_retrieval_and_sql_query() -> None:
    fake_rows = [
        {
            "id": 1,
            "section": "paddle-boards",
            "title": "Sizes",
            "content": "11' All-round: riders up to 110 kg.",
            "similarity": 0.94,
        }
    ]
    mock_conn = MagicMock()
    mock_conn.execute.return_value.fetchall.return_value = fake_rows
    mock_conn.__enter__.return_value = mock_conn

    with (
        patch("app.db.connect", return_value=mock_conn),
        override_embeddings(lambda _q: [0.1, 0.2, 0.3]),
    ):
        entries = retrieve_relevant_entries("I weigh 90 kg, which board?", top_k=2)

    assert entries == fake_rows
    sql_executed, params = mock_conn.execute.call_args[0]
    assert "embedding <=> %s::vector" in sql_executed
    assert params[2] == 2
    formatted = format_rag_context(entries)
    assert "[paddle-boards / Sizes (similarity: 0.94)]" in formatted


def test_langgraph_pipeline_with_rag_tool_calling_and_rules() -> None:
    kb_map = {
        p.stem: [{"title": t, "content": c} for _, t, c in parse_kb(p)]
        for p in (ROOT / "knowledge_base").glob("*.md")
    }
    fake_rag_rows = [
        {
            "id": 1,
            "section": "paddle-boards",
            "title": "Sizes",
            "content": "11' All-round: riders up to 110 kg.",
            "similarity": 0.91,
        }
    ]
    fake_llm = FakeLangChainAgentModel()

    with (
        patch("app.ai.agent.db.list_sections", return_value=sorted(kb_map)),
        patch("app.ai.agent.db.get_section", side_effect=lambda s: kb_map.get(s, [])),
        patch("app.db.search_knowledge_base", return_value=fake_rag_rows),
        override_embeddings(lambda _q: [0.25, 0.5, 0.75]),
        override_classifier(_mock_classify),
        override_agent_llm(fake_llm),
    ):
        # Verify LangGraph compiled graph nodes exist
        assert {"classify", "escalate_early", "retrieve_rag", "agent", "rules_guardrail"}.issubset(
            set(support_graph.nodes)
        )

        d1 = decide("Subject: Size\n\nCustomer (Tom):\nI weigh 90 kg.")
        assert d1.action == "reply"
        assert d1.section == "paddle-boards"
        assert "11'" in d1.reply
        assert any("similarity: 0.91" in msg for msg in fake_llm.seen_tool_messages)

        d2 = decide(
            "Subject: Cracked\n\nCustomer (Anna):\nPanel 4 of my HP-S3 is cracked. Order 112-4839201-5528341"
        )
        assert d2.action == "escalate"
        assert d2.section == "shelving"
        assert d2.proposed_action == "ship-panels"

        d3 = decide("Subject: Attachment\n\nCustomer (Tom):\nSee photo.", has_attachments=True)
        assert d3.action == "escalate"
        assert d3.reason == "The email has attachments"

        d4 = decide("Subject: Refund\n\nCustomer (Mark):\nI want my money back.")
        assert d4.action == "escalate"


def test_agent_output_guardrail_rejects_ai_and_rag_mentions_and_retries() -> None:
    assert validate_reply_guardrail(
        AgentReply(
            action="reply",
            reply=" ",
            reasoning="empty",
            enough_information=True,
            promises_an_action=False,
        )
    )
    assert validate_reply_guardrail(
        AgentReply(
            action="reply",
            reply="Our RAG system checked the knowledge base.",
            reasoning="leak",
            enough_information=True,
            promises_an_action=False,
        )
    )

    fake_llm = FakeLangChainAgentModel(reject_first_reply=True)
    with (
        patch("app.ai.agent.db.list_sections", return_value=["brand-and-tone"]),
        patch("app.ai.agent.db.get_section", return_value=[{"title": "Voice", "content": "Be brief."}]),
        patch("app.db.search_knowledge_base", return_value=[]),
        override_embeddings(lambda _q: [0.1, 0.2]),
        override_agent_llm(fake_llm),
    ):
        res = write_reply("Which board?", "paddle-boards")
        assert fake_llm.structured_attempts == 2
        assert "AI" not in res.reply
        assert "RAG" not in res.reply


def test_quota_guard_rate_limit_retry_and_daily_quota_fail_fast() -> None:
    calls = {"n": 0}
    sleeps: list[float] = []

    def flaky_rpm() -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise ModelHTTPError.for_category(
                ModelRateLimitError,
                status_code=429,
                model_name="gemini-3.8-flash",
                retry_after=1.0,
            )
        return "ok"

    assert run_with_quota_guard(flaky_rpm, sleep_fn=sleeps.append) == "ok"
    assert calls["n"] == 3
    assert sleeps == [1.0, 1.0]

    sleeps.clear()

    def daily_exhausted() -> str:
        raise ModelHTTPError.for_category(
            ModelQuotaExceededError,
            status_code=429,
            model_name="gemini-3.1-flash-lite",
        )

    with pytest.raises(QuotaExhaustedError):
        run_with_quota_guard(daily_exhausted, sleep_fn=sleeps.append)
    assert sleeps == []


def test_pipeline_and_poller_preserve_state_on_quota_exhaustion() -> None:
    gmail = MagicMock()
    gmail.address = "support@example.com"
    gmail.list_new_message_ids.return_value = ["m1", "m2"]
    msg1 = _make_gmail_message(msg_id="m1", thread_id="t1")
    gmail.get_message.return_value = msg1
    gmail.get_thread.return_value = {"messages": [msg1]}
    gmail.is_escalated.return_value = False

    with (
        patch("app.pipeline.db.start_event", return_value={"id": 10, "attempts": 3}),
        patch("app.pipeline.db.upsert_ticket", return_value=77) as mock_upsert,
        patch("app.pipeline.db.save_message") as mock_save_msg,
        patch("app.pipeline.db.fail_event") as mock_fail_event,
        patch("app.pipeline.decide", side_effect=QuotaExhaustedError("Quota exhausted (429)")),
        patch("app.poller.Gmail", return_value=gmail),
    ):
        with pytest.raises(QuotaExhaustedError):
            poll_once()

    mock_upsert.assert_called_once()
    mock_save_msg.assert_called_once()
    mock_fail_event.assert_called_once_with(10, "Quota exhausted (429)")
    gmail.send_reply.assert_not_called()
    gmail.add_label.assert_not_called()
    gmail.get_message.assert_called_once_with("m1")


def test_api_auth_health_poll_takeover_and_kb_embedding_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = TestClient(app)
    assert client.get("/health").json() == {"status": "ok"}

    monkeypatch.setattr(settings, "dashboard_username", "admin")
    monkeypatch.setattr(settings, "dashboard_password", "")
    assert client.get("/api/login").status_code == 401
    assert client.post("/api/poll").status_code == 401

    monkeypatch.setattr(settings, "dashboard_password", "super-secret-password")
    assert client.get("/api/login", auth=("admin", "wrong")).status_code == 401
    assert client.get("/api/login", auth=("admin", "super-secret-password")).status_code == 200

    with patch("app.main.poll_once", side_effect=QuotaExhaustedError("Free quota exhausted")):
        resp = client.post("/api/poll", auth=("admin", "super-secret-password"))
        assert resp.status_code == 429
        assert "Free quota exhausted" in resp.json()["detail"]

    with (
        patch(
            "app.main.db.takeover_ticket",
            return_value=(
                {"id": 5, "status": "escalated", "proposed_action": "human-takeover"},
                ["m1"],
            ),
        ),
        patch("app.main.Gmail") as mock_gmail_cls,
    ):
        resp = client.post("/api/tickets/5/takeover", auth=("admin", "super-secret-password"))
        assert resp.status_code == 200
        assert resp.json()["status"] == "escalated"
        mock_gmail_cls.return_value.add_label.assert_any_call("m1", ESCALATED_LABEL)
        mock_gmail_cls.return_value.add_label.assert_any_call("m1", PROCESSED_LABEL)

    monkeypatch.setattr(settings, "google_api_key", "dummy-key")
    with (
        patch(
            "app.main.db.update_knowledge_base_entry",
            return_value={"id": 1, "section": "shipping", "title": "Orders", "content": "Updated"},
        ),
        patch("app.main.embed_text", return_value=[0.1, 0.2, 0.3]) as mock_embed,
        patch("app.main.db.update_knowledge_base_embedding") as mock_update_vec,
    ):
        resp = client.put(
            "/api/knowledge-base/1",
            auth=("admin", "super-secret-password"),
            json={"title": "Orders", "content": "Updated"},
        )
        assert resp.status_code == 200
        mock_embed.assert_called_once()
        mock_update_vec.assert_called_once_with(1, [0.1, 0.2, 0.3])

    with patch("app.main.db.list_events", side_effect=psycopg.OperationalError("secret-dsn-should-not-leak")):
        resp = client.get("/api/events", auth=("admin", "super-secret-password"))
        assert resp.status_code == 503
        assert "secret-dsn-should-not-leak" not in resp.text
        assert "Database is unavailable" in resp.json()["detail"]


def test_production_requires_non_empty_dashboard_password(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setattr(settings, "dashboard_password", "")
    with pytest.raises(RuntimeError, match="DASHBOARD_PASSWORD"):
        with TestClient(app):
            pass


def test_evals_dataset_structure_and_mocked_execution() -> None:
    assert len(dataset.cases) == 18
    kb_map = {
        p.stem: [{"title": t, "content": c} for _, t, c in parse_kb(p)]
        for p in (ROOT / "knowledge_base").glob("*.md")
    }
    fake_llm = FakeLangChainAgentModel()
    with (
        patch("app.ai.agent.db.list_sections", return_value=sorted(kb_map)),
        patch("app.ai.agent.db.get_section", side_effect=lambda s: kb_map.get(s, [])),
        patch("app.db.search_knowledge_base", return_value=[]),
        override_embeddings(lambda _q: [0.1, 0.2]),
        override_classifier(_mock_classify),
        override_agent_llm(fake_llm),
    ):
        report = dataset.evaluate_sync(lambda e: decide(e), max_concurrency=1)
        assert len(report.cases) == 18
