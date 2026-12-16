"""Streamlit chat interface for the fashion PDF RAG demo."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import streamlit as st
from openai import OpenAIError

from ingest import build_index, find_pdf_files
from rag import answer_question, index_exists


def _configured_api_key() -> str:
    environment_key = os.getenv("OPENROUTER_API_KEY", "")
    if environment_key:
        return environment_key
    try:
        return str(st.secrets.get("OPENROUTER_API_KEY", ""))
    except FileNotFoundError:
        return ""


def _render_sources(sources: list[dict[str, Any]]) -> None:
    if not sources:
        return
    unique_sources = sorted(
        {(source["source"], source["page"]) for source in sources}
    )
    st.caption(
        "Sources: "
        + "; ".join(f"{filename}, page {page}" for filename, page in unique_sources)
    )
    with st.expander("Retrieved passages"):
        for source in sources:
            st.markdown(f"**{source['source']} — page {source['page']}**")
            st.write(source["text"])


def main() -> None:
    st.set_page_config(
        page_title="Fashion PDF Research Assistant",
        page_icon="🧵",
        layout="wide",
    )
    st.title("Fashion PDF Research Assistant")
    st.write(
        "Ask questions about the fashion and apparel PDFs. Answers are grounded "
        "in retrieved passages and include filename and page citations."
    )

    with st.sidebar:
        st.header("Local knowledge base")
        pdf_files = find_pdf_files()
        if pdf_files:
            st.caption(f"{len(pdf_files)} PDF(s) discovered")
            for pdf_file in pdf_files:
                try:
                    label = pdf_file.relative_to(Path(__file__).resolve().parent)
                except ValueError:
                    label = pdf_file.name
                st.text(f"• {label}")
        else:
            st.info("Add PDFs to the project root or data/pdfs/.")

        if st.button("Build / refresh PDF index", disabled=not pdf_files):
            try:
                with st.spinner("Extracting, embedding, and indexing PDFs..."):
                    chunk_count = build_index(pdf_files)
                st.success(f"Indexed {chunk_count} text chunks.")
            except (OSError, RuntimeError, ValueError) as error:
                st.error(f"Indexing failed: {error}")

        indexed = index_exists()
        st.caption("Index status: ready" if indexed else "Index status: not built")
        top_k = st.slider("Passages to retrieve", min_value=1, max_value=8, value=4)
        api_key = st.text_input(
            "OpenRouter API key",
            value=_configured_api_key(),
            type="password",
            help="Also accepted from OPENROUTER_API_KEY or Streamlit secrets.",
        )
        st.caption("The local PDF index stays on this machine.")
        if st.button("Clear conversation"):
            st.session_state.messages = []
            st.rerun()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                _render_sources(message.get("sources", []))

    question = st.chat_input("Ask a question about the PDFs")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            if not api_key:
                st.info(
                    "Add your OpenRouter API key in the sidebar or configure it "
                    "in Streamlit secrets to generate answers."
                )
            elif not indexed:
                st.info("Build the PDF index from the sidebar before asking.")
            else:
                try:
                    with st.spinner("Searching the PDFs and preparing an answer..."):
                        answer, sources = answer_question(
                            question,
                            api_key=api_key,
                            top_k=top_k,
                        )
                    st.markdown(answer)
                    _render_sources(sources)
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "sources": sources,
                        }
                    )
                except (OpenAIError, OSError, RuntimeError, ValueError) as error:
                    st.error(f"Could not answer this question: {error}")


if __name__ == "__main__":
    main()
