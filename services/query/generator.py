"""Generate a grounded answer with citations from relevant tickets."""

from collections.abc import Iterator

from services.query.ollama_client import generate, generate_stream

ANSWER_SYSTEM = (
    "You are a helpful customer support assistant. "
    "Base your answer only on the provided ticket context. "
    "Do not make up information. Cite ticket IDs."
)

ANSWER_PROMPT_TEMPLATE = """Answer the user's question using ONLY the information from the provided tickets. Cite specific ticket IDs when referencing information.

USER QUESTION: {query}

RELEVANT PAST TICKETS:
{tickets}

Instructions:
- Combine insights from multiple tickets into a unified answer
- Cite tickets by their ID shown above (like "Based on ticket [actual ID from above]...")
- Do NOT use example IDs. Use only the real ticket IDs provided
- Identify common patterns across tickets if they exist
- If the tickets don't contain enough information, say so honestly
- Keep the answer concise and actionable"""


def _format_tickets(docs: list[dict]) -> str:
    """Format relevant docs for the answer generation prompt."""
    parts = []
    for i, doc in enumerate(docs, 1):
        parts.append(
            f"[Ticket {i}] ID: {doc['pair_id']} | Brand: {doc['brand_author']}\n"
            f"Customer: {doc['customer_text']}\n"
            f"Support: {doc['brand_text']}"
        )
    return "\n\n".join(parts)


def generate_answer(query_text: str, relevant_docs: list[dict]) -> str:
    """Generate a synthesized answer with citations from relevant tickets."""
    if not relevant_docs:
        return "I couldn't find any relevant past tickets for your question."

    formatted = _format_tickets(relevant_docs)
    prompt = ANSWER_PROMPT_TEMPLATE.format(query=query_text, tickets=formatted)

    return generate(prompt, system=ANSWER_SYSTEM, temperature=0.3, max_tokens=512)


def generate_answer_stream(query_text: str, relevant_docs: list[dict]) -> Iterator[str]:
    """Generate a synthesized answer with citations, yielding tokens as they arrive."""
    if not relevant_docs:
        yield "I couldn't find any relevant past tickets for your question."
        return

    formatted = _format_tickets(relevant_docs)
    prompt = ANSWER_PROMPT_TEMPLATE.format(query=query_text, tickets=formatted)

    yield from generate_stream(prompt, system=ANSWER_SYSTEM, temperature=0.3, max_tokens=512)
