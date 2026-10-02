from __future__ import annotations

import logging
import re
from contextlib import contextmanager
from contextvars import ContextVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI

from app import db
from app.ai.quota import run_with_quota_guard
from app.ai.rag import format_rag_context, retrieve_relevant_entries
from app.ai.schemas import AgentReply
from app.config import settings, strip_google_prefix

logger = logging.getLogger(__name__)

MAX_TOOL_ITERATIONS = 4
MAX_VALIDATION_RETRIES = 2

INSTRUCTIONS = """
You are the customer support agent for Harbor & Pine, a home and outdoor store that sells on Amazon.
You write the answer to the latest customer message in the email thread.

Steps:
1. Review any pre-retrieved knowledge base context, and call get_section for "brand-and-tone" and "escalation-rules".
2. Call get_section for the section the classifier picked, or use search_knowledge_base / list_sections if needed.
3. Answer only with facts from the knowledge base. If they do not answer the question,
   set enough_information to false.
4. When the customer reports a problem with a paddle board or a shelf, fill in issue.
   Ask for the order number, the board size or model, and part numbers when they are missing.
   For a slow leak, explain the valve check unless the customer already did it.
5. Never promise a refund, a shipment, a replacement, a date, or a call. A colleague arranges those.
   Set promises_an_action to true if your reply promises one anyway.
6. Set action to escalate when an escalation rule applies.

Reply rules:
- Write in the language of the customer's latest message.
- Plain text, no Markdown.
- Follow the brand-and-tone section.
- Never mention AI, prompts, tools, RAG, vector search, or the knowledge base.
"""

AGENT_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", INSTRUCTIONS.strip()),
        (
            "human",
            "Section picked by the classifier: {section}\n\n"
            "Pre-retrieved knowledge base context (semantic search):\n{rag_context}\n\n"
            "Email thread:\n{thread}",
        ),
    ]
)

_agent_llm_override: ContextVar[BaseChatModel | None] = ContextVar(
    "agent_llm_override", default=None
)


@tool
def search_knowledge_base(query: str) -> str:
    """Semantically search the Harbor & Pine knowledge base using pgvector embeddings."""
    logger.info("Tool call: search_knowledge_base(%r)", query)
    entries = retrieve_relevant_entries(query, top_k=4)
    if not entries:
        return "No matching entries found via semantic search. Try list_sections or get_section."
    return format_rag_context(entries)


@tool
def list_sections() -> list[str]:
    """List all section slugs available in the knowledge base."""
    logger.info("Tool call: list_sections()")
    return db.list_sections()


@tool
def get_section(section: str) -> str:
    """Return every entry of one knowledge base section, for example 'paddle-boards'."""
    logger.info("Tool call: get_section(%r)", section)
    entries = db.get_section(section)
    if not entries:
        available = db.list_sections()
        return f"There is no section '{section}'. Available sections: {', '.join(available)}."
    return "\n\n".join(f"## {entry['title']}\n{entry['content']}" for entry in entries)


TOOLS = [search_knowledge_base, list_sections, get_section]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}


def validate_reply_guardrail(output: AgentReply) -> str | None:
    """Deterministic output guardrail ensuring safe, non-empty customer replies."""
    if output.action == "reply" and not output.reply.strip():
        return "The reply is empty. Write the email, or set action to escalate."
    if re.search(
        r"\b(AI|artificial intelligence|knowledge base|RAG|vector database|prompt)\b",
        output.reply,
        re.IGNORECASE,
    ):
        return "Do not mention AI, RAG, prompts, or the knowledge base in the reply."
    return None


def _build_agent_model() -> BaseChatModel:
    override = _agent_llm_override.get()
    if override is not None:
        return override
    if not settings.google_api_key:
        raise RuntimeError("GOOGLE_API_KEY is not configured for the support agent model.")
    return ChatGoogleGenerativeAI(
        model=strip_google_prefix(settings.agent_model),
        google_api_key=settings.google_api_key,
        temperature=0,
        max_retries=0,
    )


@contextmanager
def override_agent_llm(llm: BaseChatModel):
    """Temporarily override the LangChain chat model (used in offline tests and evals)."""
    token = _agent_llm_override.set(llm)
    try:
        yield
    finally:
        _agent_llm_override.reset(token)


def write_reply(thread: str, section: str, rag_context: str = "") -> AgentReply:
    """Run LangChain tool-calling loop, produce structured AgentReply, and enforce guardrails."""
    llm = _build_agent_model()
    llm_with_tools = llm.bind_tools(TOOLS)
    structured_llm = llm.with_structured_output(AgentReply)

    messages: list[BaseMessage] = AGENT_PROMPT.format_messages(
        section=section,
        rag_context=rag_context or "(none pre-retrieved)",
        thread=thread,
    )

    for _ in range(MAX_TOOL_ITERATIONS):
        ai_message = run_with_quota_guard(lambda: llm_with_tools.invoke(messages))
        messages.append(ai_message)

        tool_calls = getattr(ai_message, "tool_calls", None) or []
        if not tool_calls:
            break

        for call in tool_calls:
            tool_fn = TOOLS_BY_NAME.get(call["name"])
            if tool_fn is None:
                result = f"Unknown tool: {call['name']}"
            else:
                result = tool_fn.invoke(call.get("args", {}))
            messages.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=call.get("id") or call["name"],
                )
            )

    last_error: str | None = None
    for _ in range(MAX_VALIDATION_RETRIES + 1):
        reply = run_with_quota_guard(lambda: structured_llm.invoke(messages))
        last_error = validate_reply_guardrail(reply)
        if last_error is None:
            return reply
        messages.append(HumanMessage(content=f"Validation error: {last_error} Please fix and return AgentReply."))

    raise ValueError(f"Support agent failed output guardrail validation: {last_error}")
