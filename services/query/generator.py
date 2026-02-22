"""Generate a grounded answer with citations from relevant tickets."""

from services.query.ollama_client import generate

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
- Synthesize a helpful answer based on the tickets above
- Reference specific ticket IDs (e.g., "Based on ticket 123_456...")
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
