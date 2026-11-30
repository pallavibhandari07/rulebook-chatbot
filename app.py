"""Streamlit user interface for the GenAI Rulebook Chatbot (RAG)."""

from __future__ import annotations

import os
import streamlit as st
from dotenv import load_dotenv

from chatbot import ChatMessage, GeminiChatbotError, GeminiRAGChatbot
from pdf_loader import PDFLoadError, extract_text_from_pdf
from text_splitter import split_pages_into_chunks
from vector_store import RulebookVectorStore, build_collection_name, get_embedding_model

load_dotenv()

# Streamlit Page Config
st.set_page_config(
    page_title="Rulebook AI Assistant",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for styling
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
        color: #1E293B;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #475569;
        margin-bottom: 1.5rem;
    }
    .source-box {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 10px 14px;
        margin-top: 10px;
        font-size: 0.88rem;
    }
    .badge {
        display: inline-block;
        padding: 3px 8px;
        border-radius: 12px;
        font-size: 0.78rem;
        font-weight: 600;
        background-color: #EEF2FF;
        color: #4F46E5;
        margin-right: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def initialize_session_state() -> None:
    """Initialize state variables across Streamlit reruns."""
    if "messages" not in st.session_state:
        st.session_state.messages = []  # list[ChatMessage]
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    if "current_file_name" not in st.session_state:
        st.session_state.current_file_name = None
    if "document_stats" not in st.session_state:
        st.session_state.document_stats = {}
    if "selected_suggestion" not in st.session_state:
        st.session_state.selected_suggestion = None


def reset_document_state() -> None:
    """Clear indexed vector store, conversation, and document metadata."""
    if st.session_state.vector_store is not None:
        try:
            st.session_state.vector_store.clear()
        except Exception:
            pass
    st.session_state.vector_store = None
    st.session_state.current_file_name = None
    st.session_state.document_stats = {}
    st.session_state.messages = []
    st.session_state.selected_suggestion = None


def render_sidebar() -> tuple[str, str, int]:
    """Render sidebar configuration, PDF upload controls, and document actions."""
    with st.sidebar:
        st.title("⚙️ Settings & Document")

        # API Configuration
        st.subheader("1. Gemini Configuration")
        default_key = os.getenv("GEMINI_API_KEY", "")
        api_key = st.text_input(
            "Gemini API Key",
            value=default_key,
            type="password",
            help="Enter your Google Gemini API key or set GEMINI_API_KEY in your .env file.",
        )

        default_model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        model_name = st.selectbox(
            "Gemini Model",
            options=["gemini-2.5-flash", "gemini-2.5-pro", "gemini-1.5-flash", "gemini-1.5-pro"],
            index=0 if default_model not in ["gemini-2.5-pro", "gemini-1.5-flash", "gemini-1.5-pro"] else [
                "gemini-2.5-flash", "gemini-2.5-pro", "gemini-1.5-flash", "gemini-1.5-pro"
            ].index(default_model),
            help="Choose the Gemini model to generate grounded answers.",
        )

        top_k = st.slider("Top Chunks Retrieved (top_k)", min_value=2, max_value=8, value=4)

        st.markdown("---")
        st.subheader("2. Upload Rulebook PDF")
        uploaded_file = st.file_uploader(
            "Select a PDF document",
            type=["pdf"],
            help="Upload college rulebook, HR policy, syllabus, or compliance manual.",
        )

        # Handle new PDF upload or replacement
        if uploaded_file is not None:
            if st.session_state.current_file_name != uploaded_file.name:
                with st.spinner("Processing and indexing PDF..."):
                    try:
                        # 1. Extract text
                        doc_data = extract_text_from_pdf(uploaded_file, filename=uploaded_file.name)

                        # 2. Split into chunks
                        chunks = split_pages_into_chunks(doc_data, chunk_size=800, chunk_overlap=150)

                        # 3. Create collection and vector store
                        collection_name = build_collection_name(uploaded_file.name)
                        vstore = RulebookVectorStore(collection_name=collection_name)
                        vstore.clear()
                        vstore.add_chunks(chunks)

                        # 4. Save to session state
                        st.session_state.vector_store = vstore
                        st.session_state.current_file_name = uploaded_file.name
                        st.session_state.document_stats = {
                            "total_pages": doc_data.total_pages,
                            "active_pages": len(doc_data.pages),
                            "total_chunks": len(chunks),
                        }
                        st.session_state.messages = []  # clear chat for new document
                        st.success(f"Indexed **{uploaded_file.name}** successfully!")
                    except PDFLoadError as ple:
                        st.error(f"PDF Error: {ple}")
                    except Exception as err:
                        st.error(f"Failed to process PDF: {err}")

        # Document Status Display
        if st.session_state.current_file_name:
            stats = st.session_state.document_stats
            st.info(
                f"📄 **Active Document:** {st.session_state.current_file_name}\n\n"
                f"• **Pages:** {stats.get('total_pages', 'N/A')}\n\n"
                f"• **Indexed Chunks:** {stats.get('total_chunks', 0)}"
            )

            col_btn1, col_btn2 = st.columns(2)
            with col_btn1:
                if st.button("🗑️ Remove PDF", use_container_width=True):
                    reset_document_state()
                    st.rerun()
            with col_btn2:
                if st.button("🧹 Clear Chat", use_container_width=True):
                    st.session_state.messages = []
                    st.rerun()
        else:
            st.caption("ℹ️ No PDF loaded. Please upload a PDF above to begin asking questions.")

        return api_key, model_name, top_k


def render_sources_ui(sources: list) -> None:
    """Render clean expandable source citations below assistant answers."""
    if not sources:
        return

    # Extract unique page numbers
    unique_pages = sorted(list({chunk.page_number for chunk in sources}))
    page_str = ", ".join(f"p. {p}" for p in unique_pages)

    with st.expander(f"📚 Sources Referenced ({page_str})"):
        for i, chunk in enumerate(sources, start=1):
            st.markdown(
                f"<div class='source-box'>"
                f"<span class='badge'>Source {i}</span>"
                f"<b>Page {chunk.page_number}</b> (Score: {chunk.score:.2f})<br/>"
                f"<div style='margin-top:6px; color:#334155;'>{chunk.text}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )


def handle_user_query(query: str, api_key: str, model_name: str, top_k: int) -> None:
    """Process query against vector store and Gemini API, updating chat history."""
    if not query.strip():
        return

    vstore: RulebookVectorStore | None = st.session_state.vector_store
    if vstore is None or vstore.count() == 0:
        st.warning("⚠️ Please upload a PDF rulebook first before asking questions.")
        return

    if not api_key:
        st.error("⚠️ Gemini API key is missing. Please provide it in the sidebar or via .env file.")
        return

    # Add user message to history
    st.session_state.messages.append(ChatMessage(role="user", content=query))

    with st.spinner("Searching rulebook & generating answer..."):
        try:
            # 1. Semantic retrieval
            retrieved_chunks = vstore.query(query_text=query, top_k=top_k)

            # 2. LLM grounded answer generation
            chatbot = GeminiRAGChatbot(api_key=api_key, model_name=model_name)
            answer, used_sources = chatbot.generate_answer(
                question=query,
                retrieved_chunks=retrieved_chunks,
                conversation_history=st.session_state.messages[:-1],
            )

            # 3. Append assistant message
            st.session_state.messages.append(
                ChatMessage(role="assistant", content=answer, sources=used_sources)
            )

        except GeminiChatbotError as gce:
            st.error(f"Chatbot Error: {gce}")
            st.session_state.messages.append(
                ChatMessage(
                    role="assistant",
                    content=f"An error occurred while contacting Gemini API: {gce}",
                )
            )
        except Exception as err:
            st.error(f"Unexpected error: {err}")
            st.session_state.messages.append(
                ChatMessage(
                    role="assistant",
                    content=f"An unexpected error occurred: {err}",
                )
            )


def main() -> None:
    initialize_session_state()

    # Pre-load embedding model in the background
    get_embedding_model()

    api_key, model_name, top_k = render_sidebar()

    # Main content header
    st.markdown("<div class='main-header'>📖 Rulebook AI Assistant</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='sub-header'>"
        "Upload any policy document, college rulebook, or guidelines PDF to ask questions with strictly grounded answers."
        "</div>",
        unsafe_allow_html=True,
    )

    # Suggested Questions (Helpful for beginner users)
    if st.session_state.current_file_name:
        st.markdown("##### 💡 Suggested Questions")
        col1, col2, col3 = st.columns(3)
        suggestions = [
            "What are the key rules or policies outlined here?",
            "What are the penalties or consequences for violations?",
            "What are the eligibility criteria or requirements?",
        ]
        with col1:
            if st.button(suggestions[0], use_container_width=True):
                st.session_state.selected_suggestion = suggestions[0]
        with col2:
            if st.button(suggestions[1], use_container_width=True):
                st.session_state.selected_suggestion = suggestions[1]
        with col3:
            if st.button(suggestions[2], use_container_width=True):
                st.session_state.selected_suggestion = suggestions[2]

    # Render Chat History
    for message in st.session_state.messages:
        with st.chat_message(message.role):
            st.markdown(message.content)
            if message.role == "assistant" and message.sources:
                render_sources_ui(message.sources)

    # Check for suggested question trigger
    pending_prompt = None
    if st.session_state.selected_suggestion:
        pending_prompt = st.session_state.selected_suggestion
        st.session_state.selected_suggestion = None

    # Chat Input
    user_input = st.chat_input(
        placeholder="Ask a question about the uploaded rulebook..."
        if st.session_state.current_file_name
        else "Upload a PDF document from the sidebar to start asking questions..."
    )

    prompt_to_run = pending_prompt or user_input
    if prompt_to_run:
        handle_user_query(prompt_to_run, api_key=api_key, model_name=model_name, top_k=top_k)
        st.rerun()


if __name__ == "__main__":
    main()
