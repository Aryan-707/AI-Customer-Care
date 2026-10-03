from app.ai.graph import support_graph
from app.ai.schemas import Decision


def decide(thread: str, has_attachments: bool = False) -> Decision:
    """Run the LangGraph support workflow for an email thread. The models propose, Python decides."""
    result = support_graph.invoke({"thread": thread, "has_attachments": has_attachments})
    return result["decision"]
