from __future__ import annotations

import logging
from typing import Literal, TypedDict

import psycopg
from langgraph.graph import END, START, StateGraph

from app.ai.agent import write_reply
from app.ai.classifier import classify
from app.ai.rag import format_rag_context, retrieve_relevant_entries
from app.ai.rules import CUSTOMER_STEPS, resolve_issue
from app.ai.schemas import AgentReply, Classification, Decision

logger = logging.getLogger(__name__)


class SupportState(TypedDict, total=False):
    thread: str
    has_attachments: bool
    classification: Classification
    retrieved_docs: list[dict]
    rag_context: str
    agent_reply: AgentReply
    decision: Decision


def _escalate_decision(
    classification: Classification,
    reason: str,
    proposed_action: str | None = None,
) -> Decision:
    return Decision(
        action="escalate",
        section=classification.section,
        reply=classification.acknowledgement,
        reason=reason,
        proposed_action=proposed_action,
    )


def classify_node(state: SupportState) -> SupportState:
    classification = classify(state["thread"])
    return {"classification": classification}


def route_after_classify(
    state: SupportState,
) -> Literal["escalate_early", "retrieve_rag"]:
    if state.get("has_attachments"):
        return "escalate_early"
    if state["classification"].needs_human:
        return "escalate_early"
    return "retrieve_rag"


def escalate_early_node(state: SupportState) -> SupportState:
    classification = state["classification"]
    reason = (
        "The email has attachments"
        if state.get("has_attachments")
        else classification.reason
    )
    return {"decision": _escalate_decision(classification, reason)}


def retrieve_rag_node(state: SupportState) -> SupportState:
    try:
        docs = retrieve_relevant_entries(state["thread"], top_k=4)
        return {"retrieved_docs": docs, "rag_context": format_rag_context(docs)}
    except (RuntimeError, psycopg.Error) as err:
        # Allow tool-calling fallback (get_section) if embeddings/DB vector search are not yet seeded.
        logger.warning("RAG semantic search skipped: %s", err)
        return {"retrieved_docs": [], "rag_context": ""}


def agent_node(state: SupportState) -> SupportState:
    answer = write_reply(
        state["thread"],
        state["classification"].section,
        state.get("rag_context", ""),
    )
    return {"agent_reply": answer}


def rules_guardrail_node(state: SupportState) -> SupportState:
    classification = state["classification"]
    answer = state["agent_reply"]

    if answer.action == "escalate":
        return {"decision": _escalate_decision(classification, answer.reasoning)}
    if not answer.enough_information:
        return {
            "decision": _escalate_decision(
                classification, "The knowledge base does not answer this"
            )
        }
    if answer.issue:
        step = resolve_issue(answer.issue)
        if step not in CUSTOMER_STEPS:
            return {
                "decision": _escalate_decision(
                    classification, f"Next step: {step}", proposed_action=step
                )
            }
    if answer.promises_an_action:
        return {
            "decision": _escalate_decision(
                classification, "The reply promises an action"
            )
        }

    return {
        "decision": Decision(
            action="reply",
            section=classification.section,
            reply=answer.reply,
            reason=answer.reasoning,
        )
    }


def build_support_graph():
    """Compile the LangGraph StateGraph orchestrating classification, RAG, tool-calling agent, and rules."""
    builder = StateGraph(SupportState)
    builder.add_node("classify", classify_node)
    builder.add_node("escalate_early", escalate_early_node)
    builder.add_node("retrieve_rag", retrieve_rag_node)
    builder.add_node("agent", agent_node)
    builder.add_node("rules_guardrail", rules_guardrail_node)

    builder.add_edge(START, "classify")
    builder.add_conditional_edges(
        "classify",
        route_after_classify,
        {
            "escalate_early": "escalate_early",
            "retrieve_rag": "retrieve_rag",
        },
    )
    builder.add_edge("escalate_early", END)
    builder.add_edge("retrieve_rag", "agent")
    builder.add_edge("agent", "rules_guardrail")
    builder.add_edge("rules_guardrail", END)

    return builder.compile()


support_graph = build_support_graph()
