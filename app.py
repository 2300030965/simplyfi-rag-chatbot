import os
from pathlib import Path
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.data_loader import load_and_clean_dataset, prepare_documents
from src.rag_engine import GroundedRAGGenerator
from src.vector_store import FAISSVectorStore

load_dotenv()

DEFAULT_DATASET_PATH = Path(__file__).parent / "data" / "university_faq.csv"

st.set_page_config(
    page_title="RAG Dataset Chatbot | SimplyFI AI/ML Task",
    page_icon="📚",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading embedding model & building FAISS index...")
def build_cached_store(file_bytes: bytes | None, file_name: str, embed_model: str):
    if file_bytes is not None:
        import io
        buffer = io.BytesIO(file_bytes)
        buffer.name = file_name
        df = load_and_clean_dataset(buffer)
    else:
        df = load_and_clean_dataset(DEFAULT_DATASET_PATH)

    docs = prepare_documents(df)
    store = FAISSVectorStore(model_name=embed_model)
    store.build_index(docs)
    return df, store


st.title("📚 Grounded Dataset RAG Chatbot")
st.caption(
    "Answers strictly from the supplied dataset using Sentence Transformers + FAISS + Groq Open-Weight LLMs."
)

# Sidebar Configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    groq_api_key = st.text_input(
        "Groq API Key",
        value=os.getenv("GROQ_API_KEY", ""),
        type="password",
        help="Get a free API key at https://console.groq.com/keys",
    )

    llm_model = st.selectbox(
        "Open-Weight LLM (Groq)",
        options=[
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
            "qwen/qwen3.8-27b",
        ],
        index=0,
    )

    embed_model = st.selectbox(
        "Embedding Model",
        options=[
            "sentence-transformers/all-MiniLM-L6-v2",
            "sentence-transformers/all-mpnet-base-v2",
        ],
        index=0,
    )

    top_k = st.slider("Top-K Retrieved Records", min_value=1, max_value=6, value=3)
    min_score = st.slider(
        "Minimum Similarity Threshold",
        min_value=0.0,
        max_value=0.80,
        value=0.25,
        step=0.05,
        help="Records below this cosine similarity score are filtered out before calling the LLM.",
    )

    st.divider()
    st.subheader("📂 Dataset Selection")
    uploaded_file = st.file_uploader(
        "Upload custom CSV or JSON (optional)",
        type=["csv", "json"],
    )

    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# Load dataset and build vector index
try:
    if uploaded_file is not None:
        df, vector_store = build_cached_store(
            uploaded_file.getvalue(), uploaded_file.name, embed_model
        )
        active_dataset_name = uploaded_file.name
    else:
        df, vector_store = build_cached_store(
            None, DEFAULT_DATASET_PATH.name, embed_model
        )
        active_dataset_name = DEFAULT_DATASET_PATH.name
except Exception as exc:
    st.error(f"Dataset Error: {exc}")
    st.stop()

# Tabs for Chat, Dataset Explorer, and Evaluation
tab_chat, tab_data, tab_eval = st.tabs(
    ["💬 RAG Chatbot", "🗂️ Dataset Explorer", "📊 Evaluation Suite"]
)

with tab_chat:
    st.info(f"Active Dataset: **{active_dataset_name}** ({len(df)} cleaned records indexed)")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Render conversation history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("🔍 Retrieved Context & Similarity Scores"):
                    for src in msg["sources"]:
                        st.markdown(
                            f"**{src['doc_id']}** — Cosine Similarity: `{src['similarity_score']}`"
                        )
                        st.code(src["text"], language="text")

    # Sample quick-test prompts
    with st.expander("💡 Sample Questions to Try"):
        st.markdown(
            "- **Factual:** What is the minimum attendance requirement for end-semester exams?\n"
            "- **Paraphrased:** How much do I have to pay if I lose my student ID card?\n"
            "- **Out-of-Dataset (Anti-Hallucination Test):** Who won the FIFA World Cup in 2022?\n"
            "- **Out-of-Dataset (Domain Trap):** Does the university offer a PhD in Astrophysics?"
        )

    user_query = st.chat_input("Ask a question based strictly on the dataset...")

    if user_query:
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            if not groq_api_key.strip():
                warning_msg = "Please enter your **Groq API Key** in the left sidebar to generate answers."
                st.warning(warning_msg)
            else:
                with st.spinner("Retrieving context & generating grounded answer..."):
                    try:
                        retrieved = vector_store.retrieve(
                            query=user_query,
                            top_k=top_k,
                            min_score=min_score,
                        )
                        generator = GroundedRAGGenerator(
                            api_key=groq_api_key,
                            model_name=llm_model,
                        )
                        response = generator.generate_answer(user_query, retrieved)

                        st.markdown(response)
                        if retrieved:
                            with st.expander("🔍 Retrieved Context & Similarity Scores"):
                                for src in retrieved:
                                    st.markdown(
                                        f"**{src['doc_id']}** — Cosine Similarity: `{src['similarity_score']}`"
                                    )
                                    st.code(src["text"], language="text")
                        else:
                            st.caption("No records met the similarity threshold; fallback refusal triggered.")

                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": response,
                                "sources": retrieved,
                            }
                        )
                    except Exception as e:
                        st.error(f"Error during RAG pipeline execution: {e}")

with tab_data:
    st.subheader(f"Cleaned Dataset Preview ({len(df)} rows)")
    st.dataframe(df, use_container_width=True)

with tab_eval:
    st.subheader("Automated Retrieval & Grounding Benchmark")
    st.write(
        "Run a 12-question test suite (factual, paraphrased, and out-of-dataset queries) "
        "to verify retrieval accuracy and zero-hallucination refusal."
    )
    if st.button("▶️ Run 12-Question Benchmark", type="primary"):
        if not groq_api_key.strip():
            st.warning("Enter your Groq API Key in the sidebar first.")
        else:
            from evaluate import TEST_CASES, run_evaluation
            with st.spinner("Running benchmark across 12 test questions..."):
                results_df = run_evaluation(
                    api_key=groq_api_key,
                    model_name=llm_model,
                    embed_model=embed_model,
                    top_k=top_k,
                    min_score=min_score,
                )
            pass_rate = (results_df["Grounded_Pass"] == "PASS").mean() * 100
            st.metric("Overall Grounding & Refusal Accuracy", f"{pass_rate:.1f}%")
            st.dataframe(results_df, use_container_width=True)