"""Chain-of-Note evaluation: assess retrieved tickets for relevance before generation."""

import re

from services.query.ollama_client import generate

# Static brand-to-industry mapping for domain-aware relevance filtering.
# Derived from the 105 unique brand_author values in the dataset.
BRAND_INDUSTRY: dict[str, str] = {
    # Airlines & Air Travel
    "AirAsiaSupport": "Airlines", "AlaskaAir": "Airlines", "AmericanAir": "Airlines",
    "British_Airways": "Airlines", "Delta": "Airlines", "JetBlue": "Airlines",
    "SouthwestAir": "Airlines", "SW_Help": "Airlines", "VirginAmerica": "Airlines",
    "VirginAtlantic": "Airlines",
    # Rail & Transit
    "VirginTrains": "Rail", "GWRHelp": "Rail", "LondonMidland": "Rail",
    "nationalrailenq": "Rail", "TfL": "Transit",
    # Ride-share & Delivery
    "AskLyft": "Rideshare", "Uber_Support": "Rideshare",
    "DoorDash_Help": "Food Delivery", "Postmates_Help": "Food Delivery",
    # Lodging & Vacation Rentals
    "AirbnbHelp": "Vacation Rentals", "HiltonHelp": "Hotels",
    "IHGService": "Hotels", "Kimpton": "Hotels",
    # Telecom & Internet
    "ATT": "Telecom", "TMobileHelp": "Telecom", "VerizonSupport": "Telecom",
    "sprintcare": "Telecom", "O2": "Telecom", "comcastcares": "Internet/Cable",
    "CoxHelp": "Internet/Cable", "Ask_Spectrum": "Internet/Cable",
    "CenturyLinkHelp": "Internet/Cable", "BoostCare": "Telecom",
    "USCellularCares": "Telecom", "VMUcare": "Telecom",
    "airtel_care": "Telecom", "idea_cares": "Telecom",
    "GloCare": "Telecom", "MTNC_Care": "Telecom",
    "AskTigogh": "Telecom", "Safaricom_Care": "Telecom",
    # Tech & Software
    "AppleSupport": "Tech", "MicrosoftHelps": "Tech", "DellCares": "Tech",
    "HPSupport": "Tech", "AWSSupport": "Cloud", "AzureSupport": "Cloud",
    "GoDaddyHelp": "Web Hosting", "mediatemplehelp": "Web Hosting",
    "DropboxSupport": "Cloud", "OfficeSupport": "Tech",
    "AdobeCare": "Software", "NortonSupport": "Software",
    "PearsonSupport": "Education", "asksalesforce": "Software",
    "OPPOCareIN": "Tech", "AskSeagate": "Tech", "NeweggService": "Tech Retail",
    "TwitterSupport": "Social Media", "YahooCare": "Tech",
    # Gaming
    "XboxSupport": "Gaming", "AskPlayStation": "Gaming",
    "ATVIAssist": "Gaming",
    # Streaming & Music
    "SpotifyCares": "Music Streaming", "hulu_support": "Video Streaming",
    "GooglePlayMusic": "Music Streaming", "PandoraSupport": "Music Streaming",
    # Retail & E-commerce
    "AmazonHelp": "E-commerce", "AskTarget": "Retail", "Walmart": "Retail",
    "Tesco": "Retail", "sainsburys": "Retail", "marksandspencer": "Retail",
    "Morrisons": "Retail", "AldiUK": "Retail", "ArgosHelpers": "Retail",
    "AskeBay": "E-commerce", "MOO": "Retail", "sizehelpteam": "Retail",
    "GreggsOfficial": "Retail", "NikeSupport": "Retail",
    # Food & Restaurants
    "ChipotleTweets": "Restaurants", "McDonalds": "Restaurants",
    "TacoBellTeam": "Restaurants", "DunkinDonuts": "Restaurants",
    "KFC_UKI_Help": "Restaurants", "ArbysCares": "Restaurants",
    "CarlsJr": "Restaurants", "JackBox": "Restaurants",
    "AskPapaJohns": "Restaurants", "askpanera": "Restaurants",
    # Finance & Payments
    "AskAmex": "Finance", "AskCiti": "Finance", "BofA_Help": "Finance",
    "ChaseSupport": "Finance", "Ask_WellsFargo": "Finance",
    "AskRBC": "Finance", "AskVirginMoney": "Finance",
    "AskPayPal": "Payments", "AskRobinhood": "Finance", "askvisa": "Finance",
    # Insurance
    "ask_progressive": "Insurance",
    # Personal Care
    "AskDSC": "Personal Care",
    # Device Protection
    "AsurionCares": "Device Insurance",
    # Other
    "SCsupport": "Telecom",
}


def _get_industry(brand: str) -> str:
    """Look up the industry for a brand, defaulting to 'Other'."""
    return BRAND_INDUSTRY.get(brand, "Other")


CON_SYSTEM = (
    "You are a strict relevance judge. Follow the steps exactly. Be brief."
)

CON_PROMPT_TEMPLATE = """Step 1: Identify the industry the question is about. Some questions target a specific industry (e.g. "flight refund" = Airlines). Others are general and not tied to any industry (e.g. "how do I reset my password"). Write "General" if no specific industry applies.

Step 2: For each ticket, compare its industry tag to the question's industry. Rate HIGH, MEDIUM, or LOW.

RULES:
- If the question targets a specific industry, tickets from a DIFFERENT industry must be rated LOW regardless of keyword overlap.
- If the question is General (no specific industry), rate based on topic relevance alone — do not penalize for industry.

Question: {query}

{tickets}

First write: "Question industry: [industry or General]"
Then rate each ticket on one line:
1. HIGH/MEDIUM/LOW - reason (compare ticket industry to question industry)
2. ...and so on for all tickets."""


def _format_tickets_for_con(tickets: list[dict]) -> str:
    """Format tickets as a numbered list for the CoN evaluation prompt."""
    parts = []
    for i, doc in enumerate(tickets, 1):
        industry = _get_industry(doc["brand_author"])
        parts.append(
            f"{i}. [{doc['brand_author']} | {industry}] "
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
