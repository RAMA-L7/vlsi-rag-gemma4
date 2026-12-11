"""Streamlit chat UI for the VLSI RAG application."""

import streamlit as st

from src.api import get_pipeline


def main() -> None:
    st.title("VLSI RAG")
    pipeline = get_pipeline()
    if "messages" not in st.session_state:
        st.session_state.messages = []
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    if prompt := st.chat_input("Ask a VLSI question"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            result = pipeline.query(prompt)
            st.markdown(result["answer"])
            citations = result["citations"][:4]
            if citations:
                with st.expander("Sources"):
                    for citation in citations:
                        index = int(citation[2:-1])
                        chunk = pipeline.last_chunks[index - 1]
                        st.markdown(f"**{citation}**")
                        st.write(chunk.text)
                        st.caption(f"source: {chunk.source}  page: {chunk.page}")


if __name__ == "__main__":
    main()
