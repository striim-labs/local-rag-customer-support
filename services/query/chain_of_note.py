"""Chain-of-Note evaluation: assess retrieved tickets for relevance before generation."""

import re

from services.query.ollama_client import generate

CON_SYSTEM = (
    "You are a relevance judge. Rate each ticket HIGH, MEDIUM, or LOW. Be brief."
)

CON_PROMPT_TEMPLATE = """Rate each ticket's relevance to the question.

Question: {query}

{tickets}

Rate each ticket on one line. Include a short reason after the rating:
1. HIGH - same issue with login errors
2. LOW - about a different product
...and so on for all tickets."""


def _format_tickets_for_con(tickets: list[dict]) -> str:
    """Format tickets as a numbered list for the CoN evaluation prompt."""
    parts = []
    for i, doc in enumerate(tickets, 1):
        parts.append(
            f"{i}. [{doc['brand_author']}] "
            f"Customer: {doc['customer_text'][:120]} | "
            f"Support: {doc['brand_text'][:120]}"
        )
    return "\n".join(parts)


def _parse_con_response(response: str, tickets: list[dict]) -> list[dict]:
    """Parse the CoN LLM output into structured notes.

    Expects numbered lines like:
      1. HIGH - reason text
      2. LOW - different topic
    """
    valid_levels = {"HIGH", "MEDIUM", "LOW"}
    notes = []
    parsed_indices = set()

    for line in response.split("\n"):
        line = line.strip()
        if not line:
            continue

        # Match lines starting with a number (e.g., "1.", "1)", "1:", "1 ")
        m = re.match(r'^(\d+)\s*[.):]\s*(.+)', line)
        if not m:
            continue

        idx = int(m.group(1))
        rest = m.group(2).strip()

        # Skip out-of-range or duplicate indices
        if idx < 1 or idx > len(tickets) or idx in parsed_indices:
            continue

        # Find the relevance level in the rest of the line
        relevance = None
        for level in valid_levels:
            if level in rest.upper():
                relevance = level
                break

        if not relevance:
            continue

        # Extract reason: everything after the rating keyword
        upper_rest = rest.upper()
        level_pos = upper_rest.find(relevance)
        reason = rest[level_pos + len(relevance):].strip()
        reason = re.sub(r'^[\s\-:,]+', '', reason)
        if not reason:
            reason = "No reason provided."

        parsed_indices.add(idx)
        ticket = tickets[idx - 1]
        notes.append({
            "pair_id": ticket["pair_id"],
            "relevance": relevance,
            "reason": reason,
        })

    # Fallback: if parsing produced fewer than 2 notes, mark all as HIGH
    if len(notes) < 2:
        print(f"  [CoN] WARNING: Only parsed {len(notes)} notes, falling back to all HIGH")
        return [
            {"pair_id": t["pair_id"], "relevance": "HIGH", "reason": "Fallback: parsing failed."}
            for t in tickets
        ]

    return notes


def evaluate_tickets(
    query_text: str,
    tickets: list[dict],
) -> tuple[list[dict], list[dict]]:
    """Evaluate retrieved tickets for relevance using Chain-of-Note.

    Returns:
        (relevant_tickets, all_notes)
        - relevant_tickets: list of ticket dicts rated HIGH relevance
        - all_notes: list of dicts with keys: pair_id, relevance, reason
    """
    formatted = _format_tickets_for_con(tickets)
    prompt = CON_PROMPT_TEMPLATE.format(query=query_text, tickets=formatted)

    response = generate(prompt, system=CON_SYSTEM, temperature=0.1, max_tokens=600)

    # Check for LLM errors
    if response.startswith("[ERROR]"):
        print(f"  [CoN] LLM error, falling back to all tickets: {response}")
        fallback_notes = [
            {"pair_id": t["pair_id"], "relevance": "HIGH", "reason": "Fallback: LLM error."}
            for t in tickets
        ]
        return tickets, fallback_notes

    all_notes = _parse_con_response(response, tickets)

    # Build lookup from notes
    note_map = {n["pair_id"]: n for n in all_notes}

    # Filter to HIGH relevance tickets
    relevant_tickets = [
        t for t in tickets
        if note_map.get(t["pair_id"], {}).get("relevance") == "HIGH"
    ]

    # Edge case: no HIGH tickets — escalate the best MEDIUM
    if not relevant_tickets:
        medium_tickets = [
            t for t in tickets
            if note_map.get(t["pair_id"], {}).get("relevance") == "MEDIUM"
        ]
        if medium_tickets:
            relevant_tickets = [medium_tickets[0]]
            note_map[medium_tickets[0]["pair_id"]]["relevance"] = "HIGH"
            print("  [CoN] No HIGH tickets, escalated best MEDIUM to HIGH")
        else:
            relevant_tickets = tickets
            for note in all_notes:
                note["relevance"] = "HIGH"
            print("  [CoN] No HIGH or MEDIUM tickets, passing all through")

    # Ensure all input tickets have a note entry (for UI display)
    for t in tickets:
        if t["pair_id"] not in note_map:
            all_notes.append({
                "pair_id": t["pair_id"],
                "relevance": "LOW",
                "reason": "Not evaluated (parsing did not produce a note for this ticket).",
            })

    return relevant_tickets, all_notes
