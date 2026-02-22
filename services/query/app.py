"""Streamlit chat UI for the RAG customer support assistant."""

import os
import sys
import time

import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from services.query.retriever import retrieve
from services.query.generator import generate_answer_stream
from services.query.chain_of_note import evaluate_tickets

TOP_K = int(os.environ.get("RAG_TOP_K", "8"))
CON_ENABLED = os.environ.get("CON_ENABLED", "true").lower() == "true"

st.set_page_config(
    page_title="Customer Support RAG",
    layout="wide",
)

st.title("Customer Support RAG Assistant")
st.caption(
    "Ask questions about past customer support interactions. "
    "Answers are grounded in real historical tickets with citations."
)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        if msg["role"] == "assistant":
            # Show CoN analysis expander for past messages
            if msg.get("con_notes"):
                relevant_count = len(msg.get("tickets", []))
                total_count = len(msg.get("all_tickets", []))
                with st.expander(f"Chain-of-Note Analysis ({relevant_count} of {total_count} tickets passed)"):
                    for note in msg["con_notes"]:
                        if note["relevance"] == "HIGH":
                            icon = "\U0001f7e2"
                        elif note["relevance"] == "MEDIUM":
                            icon = "\U0001f7e1"
                        else:
                            icon = "\u26aa"
                        st.markdown(
                            f"{icon} **{note['pair_id']}** — {note['relevance']}\n\n"
                            f"> {note['reason']}"
                        )
                        st.divider()

            if msg.get("tickets"):
                with st.expander(f"Referenced Tickets ({len(msg['tickets'])})"):
                    for doc in msg["tickets"]:
                        st.markdown(
                            f"**{doc['pair_id']}** [{doc['brand_author']}] "
                            f"(similarity: {doc['score']:.4f})"
                        )
                        st.markdown(f"> **Customer:** {doc['customer_text']}")
                        st.markdown(f"> **Support:** {doc['brand_text']}")
                        st.divider()

# Chat input
if query := st.chat_input("Ask a question about customer support tickets..."):
    # Display user message
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    # Process RAG pipeline
    with st.chat_message("assistant"):
        start = time.time()

        # Steps 1-2: Retrieve and evaluate (non-streamed, under spinner)
        with st.spinner("Searching tickets and evaluating relevance..."):
            # Step 1: Retrieve
            tickets = retrieve(query, top_k=TOP_K)
            t_retrieve = time.time() - start

            # Step 2: Chain-of-Note evaluation
            if CON_ENABLED:
                t_con_start = time.time()
                relevant_tickets, con_notes = evaluate_tickets(query, tickets)
                t_eval = time.time() - t_con_start
            else:
                relevant_tickets, con_notes = tickets, None
                t_eval = 0.0

        # Step 3: Generate answer (streamed directly into chat)
        t_gen_start = time.time()
        answer = st.write_stream(generate_answer_stream(query, relevant_tickets))
        t_gen = time.time() - t_gen_start

        elapsed = time.time() - start

        # Display timing caption
        if CON_ENABLED and con_notes:
            st.caption(
                f"Answered in {elapsed:.1f}s | "
                f"{len(relevant_tickets)} of {len(tickets)} tickets used (CoN filtered) | "
                f"Eval: {t_eval:.1f}s, Gen: {t_gen:.1f}s"
            )
        else:
            st.caption(f"Answered in {elapsed:.1f}s | {len(relevant_tickets)} tickets referenced")

        # Show CoN analysis expander
        if CON_ENABLED and con_notes:
            with st.expander(f"Chain-of-Note Analysis ({len(relevant_tickets)} of {len(tickets)} tickets passed)"):
                for note in con_notes:
                    if note["relevance"] == "HIGH":
                        icon = "\U0001f7e2"
                    elif note["relevance"] == "MEDIUM":
                        icon = "\U0001f7e1"
                    else:
                        icon = "\u26aa"
                    st.markdown(
                        f"{icon} **{note['pair_id']}** — {note['relevance']}\n\n"
                        f"> {note['reason']}"
                    )
                    st.divider()

        # Show referenced tickets (only those that passed CoN filtering)
        with st.expander(f"Referenced Tickets ({len(relevant_tickets)})"):
            for doc in relevant_tickets:
                st.markdown(
                    f"**{doc['pair_id']}** [{doc['brand_author']}] "
                    f"(similarity: {doc['score']:.4f})"
                )
                st.markdown(f"> **Customer:** {doc['customer_text']}")
                st.markdown(f"> **Support:** {doc['brand_text']}")
                st.divider()

    # Save to session state
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "tickets": relevant_tickets,
        "all_tickets": tickets,
        "con_notes": con_notes,
    })
