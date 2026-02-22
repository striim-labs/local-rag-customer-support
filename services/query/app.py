"""Streamlit chat UI for the RAG customer support assistant."""

import os
import sys
import time

import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from services.query.retriever import retrieve
from services.query.generator import generate_answer

TOP_K = int(os.environ.get("RAG_TOP_K", "5"))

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

        if msg["role"] == "assistant" and msg.get("tickets"):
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
        with st.spinner("Searching and generating answer..."):
            start = time.time()

            # Step 1: Retrieve
            tickets = retrieve(query, top_k=TOP_K)

            # Step 2: Generate answer
            answer = generate_answer(query, tickets)

            elapsed = time.time() - start

        # Display answer
        st.markdown(answer)
        st.caption(f"Answered in {elapsed:.1f}s | {len(tickets)} tickets referenced")

        # Show referenced tickets
        with st.expander(f"Referenced Tickets ({len(tickets)})"):
            for doc in tickets:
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
        "tickets": tickets,
    })
