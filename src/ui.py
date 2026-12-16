"""Streamlit chat UI for the VLSI RAG application."""

import streamlit as st

from src.api import get_pipeline


PAGE_TITLE = "VLSI RAG Chatbot"
PAGE_ICON = "🔬"

_CUSTOM_CSS = """
<style>
/* Hide Streamlit branding */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* Main container */
.main .block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 900px;
}

/* App header */
.app-header {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    color: #ffffff;
    padding: 1.5rem 2rem;
    border-radius: 12px;
    margin-bottom: 1.5rem;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
}
.app-header h1 {
    margin: 0;
    font-size: 1.75rem;
    font-weight: 700;
    letter-spacing: -0.025em;
}
.app-header p {
    margin: 0.25rem 0 0;
    font-size: 0.95rem;
    color: #cbd5e1;
}

/* Sidebar styling */
.sidebar .sidebar-content {
    background: #f8fafc;
    border-right: 1px solid #e2e8f0;
}

/* Chat message styling */
.stChatMessage {
    padding: 1rem;
    border-radius: 10px;
    margin-bottom: 1rem;
}

/* User message */
.stChatMessage[data-testid="stChatMessage"] {
    border: 1px solid #e2e8f0;
}

/* Assistant message */
.stChatMessage div[data-testid="stChatMessageContent"] {
    background: #f8fafc;
}

/* Source card */
.source-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 0.75rem 1rem;
    margin-bottom: 0.5rem;
    font-size: 0.875rem;
}
.source-card h5 {
    margin: 0 0 0.5rem 0;
    font-size: 0.85rem;
    color: #0f172a;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.source-card p {
    margin: 0;
    color: #334155;
    line-height: 1.4;
}
.source-card .meta {
    margin-top: 0.5rem;
    font-size: 0.75rem;
    color: #64748b;
    display: flex;
    gap: 1rem;
}

/* Metric cards */
.metric-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 1rem;
    text-align: center;
}
.metric-card .value {
    font-size: 1.5rem;
    font-weight: 700;
    color: #0f172a;
}
.metric-card .label {
    font-size: 0.75rem;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

/* Divider */
.divider {
    height: 1px;
    background: #e2e8f0;
    margin: 1rem 0;
}

/* Welcome box */
.welcome-box {
    background: #f1f5f9;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 1.5rem;
    margin-bottom: 1.5rem;
}
.welcome-box h3 {
    margin: 0 0 0.5rem 0;
    color: #0f172a;
    font-size: 1.1rem;
}
.welcome-box ul {
    margin: 0;
    padding-left: 1.25rem;
    color: #334155;
}
.welcome-box li {
    margin-bottom: 0.25rem;
}
</style>
"""


def _render_header() -> None:
    st.markdown(
        """
        <div class="app-header">
            <h1>🔬 VLSI RAG Chatbot</h1>
            <p>Retrieval-Augmented Generation for VLSI/EDA domain knowledge</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar(pipeline) -> None:
    with st.sidebar:
        st.markdown("### System Status")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(
                '<div class="metric-card">'
                '<div class="value">✅</div>'
                '<div class="label">llama-server</div>'
                "</div>",
                unsafe_allow_html=True,
            )
        with col2:
            st.markdown(
                '<div class="metric-card">'
                '<div class="value">✅</div>'
                '<div class="label">FastAPI</div>'
                "</div>",
                unsafe_allow_html=True,
            )

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

        st.markdown("### Model")
        st.caption("Base: gemma-4-E4B-it-Q4_K_M")
        st.caption("Adapter: vlsi-gemma4-e4b-raft-v4-lora-f16")
        st.caption("Temperature: 0.2 | Top-k: 4")

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

        st.markdown("### About")
        st.markdown(
            "Ask questions about VLSI/EDA topics covered in the ingested "
            "documents — setup/hold timing, SDC constraints, DRC rules, "
            "CDC, floorplanning, and more."
        )

        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()


def _render_sources(pipeline) -> None:
    if not pipeline.last_chunks:
        return
    with st.expander("📚 Sources", expanded=False):
        for index, chunk in enumerate(pipeline.last_chunks, start=1):
            st.markdown(
                f"""
                <div class="source-card">
                    <h5>[C{index}]</h5>
                    <p>{chunk.text}</p>
                    <div class="meta">
                        <span>📄 {chunk.source}</span>
                        <span>📖 p. {chunk.page}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def main() -> None:
    st.set_page_config(
        page_title=PAGE_TITLE,
        page_icon=PAGE_ICON,
        layout="centered",
        initial_sidebar_state="expanded",
    )

    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)
    _render_header()

    pipeline = get_pipeline()
    _render_sidebar(pipeline)

    # Welcome message on first load
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Hello! I'm your VLSI RAG assistant. "
                    "Ask me about setup/hold timing, SDC constraints, DRC rules, "
                    "clock domain crossing, floorplanning, or any other VLSI/EDA "
                    "topic covered in the ingested documents."
                ),
            }
        ]

    # Render chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    if prompt := st.chat_input("Ask a VLSI question..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            result = pipeline.query(prompt)
            st.markdown(result["answer"])

            if result["citations"] and not pipeline.last_greeting:
                _render_sources(pipeline)

        st.session_state.messages.append(
            {"role": "assistant", "content": result["answer"]}
        )


if __name__ == "__main__":
    main()