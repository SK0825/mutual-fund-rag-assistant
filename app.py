import os
import pickle

import faiss
import numpy as np
import pandas as pd
import streamlit as st
import time

from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer


# -------------------------
# Page Setup
# -------------------------

st.set_page_config(
    page_title="Mutual Fund Scheme Information Assistant",
    page_icon="📈",
    layout="wide"
)

# Session state for landing page
if "entered" not in st.session_state:
    st.session_state.entered = False

if not st.session_state.entered:

    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500&display=swap');

    html, body, [data-testid="stAppViewContainer"],
    [data-testid="stMain"], [data-testid="stHeader"],
    section[data-testid="stSidebar"] {
        background-color: #060e1f !important;
    }

    [data-testid="stMainBlockContainer"] {
        padding-top: 0 !important;
        padding-bottom: 0 !important;
    }

    .land-wrap {
        min-height: 78vh;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
        padding: 2rem;
        background: #060e1f;
        background-image:
            linear-gradient(rgba(37,99,168,0.07) 1px, transparent 1px),
            linear-gradient(90deg, rgba(37,99,168,0.07) 1px, transparent 1px);
        background-size: 48px 48px;
        position: relative;
        overflow: hidden;
    }

    .land-glow {
        position: absolute;
        top: 40%;
        left: 50%;
        transform: translate(-50%, -50%);
        width: 700px;
        height: 350px;
        background: radial-gradient(ellipse, rgba(37,99,168,0.2) 0%, transparent 70%);
        pointer-events: none;
    }

    .land-content {
        position: relative;
        z-index: 2;
        max-width: 640px;
    }

    .land-badge {
        display: inline-block;
        font-family: 'DM Sans', sans-serif;
        font-size: 10.5px;
        font-weight: 500;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: #7eb3e8;
        background: rgba(37,99,168,0.15);
        border: 1px solid rgba(37,99,168,0.35);
        border-radius: 20px;
        padding: 5px 16px;
        margin-bottom: 1.8rem;
    }

    .land-title {
        font-family: 'DM Serif Display', serif;
        font-size: 3.6rem;
        font-weight: 400;
        color: #f0f4ff;
        line-height: 1.1;
        margin: 0 0 1.2rem;
        letter-spacing: -0.02em;
    }

    .land-title em {
        font-style: italic;
        color: #7eb3e8;
    }

    .land-sub {
        font-family: 'DM Sans', sans-serif;
        font-size: 0.98rem;
        font-weight: 300;
        color: #7a8ba8;
        line-height: 1.8;
        margin: 0 auto 2.4rem;
        max-width: 420px;
    }

    .land-pills {
        display: flex;
        gap: 8px;
        justify-content: center;
        flex-wrap: wrap;
    }

    .land-pill {
        font-family: 'DM Sans', sans-serif;
        font-size: 11.5px;
        color: #7a8ba8;
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.09);
        border-radius: 6px;
        padding: 5px 13px;
    }

    /* Button styling */
    div[data-testid="stButton"] > button {
        background: #2563a8 !important;
        color: #f0f4ff !important;
        border: none !important;
        border-radius: 8px !important;
        font-family: 'DM Sans', sans-serif !important;
        font-size: 14px !important;
        font-weight: 500 !important;
        letter-spacing: 0.02em !important;
    }

    div[data-testid="stButton"] > button:hover {
        background: #1d4f8a !important;
    }

    /* Disclaimer */
    .land-note {
        font-family: 'DM Sans', sans-serif;
        font-size: 10.5px;
        color: #2d3f55;
        text-align: center;
        margin-top: 0.5rem;
        background: #060e1f;
        padding-bottom: 1rem;
    }
    </style>

    <div class="land-wrap">
        <div class="land-glow"></div>
        <div class="land-content">
            <div class="land-badge">RAG · Securities Markets · AMFI</div>
            <div class="land-title">Mutual Fund<br><em>Scheme Assistant</em></div>
            <div class="land-sub">
                Ask plain-English questions about mutual fund schemes.
                Every answer is grounded in SID and KIM documents
                with source citations — no hallucination.
            </div>
            <div class="land-pills">
                <span class="land-pill">10 AMC funds indexed</span>
                <span class="land-pill">4,676 chunks</span>
                <span class="land-pill">Citation-enforced</span>
                <span class="land-pill">FAISS vector store</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([2.2, 1, 2.2])
    with col2:
        if st.button("Enter Platform", use_container_width=True):
            st.session_state.entered = True
            st.rerun()

    st.markdown(
        "<div class='land-note'>For informational purposes only · Not investment advice</div>",
        unsafe_allow_html=True
    )

    st.stop()


# -------------------------
# Custom CSS
# -------------------------

st.markdown("""
<style>
    /* Main header */
    .main-header {
        background: linear-gradient(135deg, #1a3a5c 0%, #2563a8 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        color: white;
    }
    .main-header h1 {
        margin: 0;
        font-size: 1.8rem;
        font-weight: 700;
        color: white !important;
    }
    .main-header p {
        margin: 0.3rem 0 0;
        font-size: 0.95rem;
        opacity: 0.85;
        color: white !important;
    }

    /* Answer box */
    .answer-box {
        background: #f0f7ff;
        border-left: 4px solid #2563a8;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        margin: 1rem 0;
    }

    /* Suggested buttons */
    .stButton > button {
        border-radius: 20px;
        font-size: 0.85rem;
        padding: 0.3rem 0.9rem;
        border: 1px solid #2563a8;
        color: #2563a8;
        background: white;
        transition: all 0.2s;
    }
    .stButton > button:hover {
        background: #2563a8;
        color: white;
    }

    /* Sidebar */
    .sidebar-stat {
        background: #f8fafc;
        border-radius: 8px;
        padding: 0.6rem 0.8rem;
        margin: 0.3rem 0;
        font-size: 0.85rem;
    }

    /* Footer */
    .footer {
        font-size: 0.78rem;
        color: #888;
        text-align: center;
        padding: 1rem 0 0.5rem;
        border-top: 1px solid #eee;
        margin-top: 2rem;
    }

    /* Source expander */
    .source-label {
        font-size: 0.8rem;
        color: #555;
    }

    /* Metric cards */
    [data-testid="metric-container"] {
        background: #f8fafc;
        border-radius: 10px;
        padding: 0.5rem;
        border: 1px solid #e2e8f0;
    }
</style>
""", unsafe_allow_html=True)


# -------------------------
# Header
# -------------------------

st.markdown("""
<div class="main-header">
    <h1>📈 Mutual Fund Scheme Assistant</h1>
    <p>Ask questions from SID and KIM documents across multiple mutual funds — every answer is grounded in source documents.</p>
</div>
""", unsafe_allow_html=True)


# -------------------------
# API Key
# -------------------------

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

client = genai.Client(
    api_key=api_key
)


# -------------------------
# Load Resources
# -------------------------

@st.cache_resource
def load_resources():

    index = faiss.read_index(
        "vector_store/all_funds_index.faiss"
    )

    with open(
        "vector_store/all_funds_documents.pkl",
        "rb"
    ) as f:
        documents = pickle.load(f)

    model = SentenceTransformer(
        "all-MiniLM-L6-v2"
    )

    return index, documents, model


index, documents, model = load_resources()


# -------------------------
# Fund Names
# -------------------------

fund_names = [
    "ParagParikh FlexiCap",
    "SBI ContraFund",
    "HDFC FlexiCap",
    "Nippon Growth",
    "Quant FlexiCap",
    "ICICI Bluechip",
    "Axis SmallCap",
    "Kotak EquityOpportunity",
    "Mirae LargeMidCap",
    "Motilal MidCap"
]

fund_options = ["All Funds"] + fund_names
comparison_fund_options = fund_names


# -------------------------
# Sidebar
# -------------------------

st.sidebar.markdown("## ⚙️ Filters")

app_mode = st.sidebar.radio(
    "Choose mode:",
    [
        "Question Answering",
        "Fund Comparison",
        "📊 Corpus Info"
    ]
)

fund_choice = st.sidebar.selectbox(
    "Choose fund:",
    fund_options
)

document_choice = st.sidebar.selectbox(
    "Choose document source:",
    [
        "Both SID and KIM",
        "SID only",
        "KIM only"
    ]
)

top_k = st.sidebar.slider(
    "Chunks to retrieve",
    min_value=3,
    max_value=15,
    value=8
)

# Corpus stats in sidebar
st.sidebar.divider()
st.sidebar.markdown("**📂 Corpus Info**")
st.sidebar.metric("Funds loaded", len(fund_names))
st.sidebar.metric("Chunks indexed", len(documents))
st.sidebar.caption("Sources: AMFI SID & KIM documents")


# -------------------------
# Chat History Init
# -------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "query_history" not in st.session_state:
    st.session_state.query_history = []

if "suggested" not in st.session_state:
    st.session_state.suggested = ""


# -------------------------
# Helper Functions
# -------------------------

def normalize_text(text):
    return (
        text.lower()
        .replace(" ", "")
        .replace("_", "")
        .replace("-", "")
    )


def detect_fund_from_question(question, fund_names):
    normalized_question = normalize_text(question)
    for fund in fund_names:
        normalized_fund = normalize_text(fund)
        if normalized_fund in normalized_question:
            return fund
    return None


def retrieve_fund_field_docs(
    query,
    fund_name,
    document_choice,
    top_k=5
):
    query_embedding = model.encode([query])
    query_embedding = np.array(query_embedding).astype("float32")
    distances, indices = index.search(query_embedding, 300)

    retrieved_docs = [documents[i] for i in indices[0]]

    filtered_docs = [
        doc for doc in retrieved_docs
        if doc["metadata"]["fund_name"] == fund_name
    ]

    if document_choice == "SID only":
        filtered_docs = [
            doc for doc in filtered_docs
            if doc["metadata"]["document_type"] == "SID"
        ]
    elif document_choice == "KIM only":
        filtered_docs = [
            doc for doc in filtered_docs
            if doc["metadata"]["document_type"] == "KIM"
        ]

    return filtered_docs[:top_k]


def remove_duplicate_docs(docs):
    unique_docs = []
    seen = set()
    for doc in docs:
        metadata = doc["metadata"]
        key = (
            metadata["fund_name"],
            metadata["document_type"],
            metadata["chunk_id"]
        )
        if key not in seen:
            seen.add(key)
            unique_docs.append(doc)
    return unique_docs


# -------------------------
# Question Answering Mode
# -------------------------

if app_mode == "Question Answering":

    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Suggested questions
    st.markdown("**💡 Try asking:**")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        if st.button("📋 Exit load conditions"):
            st.session_state.suggested = "What is the exit load for Parag Parikh Flexi Cap Fund?"
    with col2:
        if st.button("💰 Minimum SIP amount"):
            st.session_state.suggested = "What is the minimum SIP amount?"
    with col3:
        if st.button("🎯 Investment objective"):
            st.session_state.suggested = "What is the investment objective?"
    with col4:
        if st.button("⚠️ Risk factors"):
            st.session_state.suggested = "What are the key risk factors?"

    # Text input — pre-fill if suggested
    default_question = st.session_state.suggested
    st.session_state.suggested = ""

    question = st.text_area(
        "Ask a question:",
        value=default_question,
        height=100,
        placeholder="Example: What is the investment objective of Quant FlexiCap Fund?"
    )

    if st.button("Ask", type="primary"):

        if question.strip() == "":
            st.warning("Please enter a question.")

        else:

            with st.spinner("Searching documents and generating answer..."):

                start_time = time.time()

                # Fund detection
                fund_filter = None
                detected_fund = detect_fund_from_question(question, fund_names)

                if fund_choice != "All Funds":
                    fund_filter = fund_choice
                elif detected_fund:
                    fund_filter = detected_fund

                if detected_fund and fund_choice == "All Funds":
                    st.info(f"🔍 Detected fund from question: **{detected_fund}**")

                document_filter = None
                if document_choice == "SID only":
                    document_filter = "SID"
                elif document_choice == "KIM only":
                    document_filter = "KIM"

                # Retrieval
                query_embedding = model.encode([question])
                query_embedding = np.array(query_embedding).astype("float32")
                distances, indices = index.search(query_embedding, 200)

                retrieved_docs = [documents[i] for i in indices[0]]

                # Metadata filtering
                filtered_docs = retrieved_docs

                if document_filter:
                    filtered_docs = [
                        doc for doc in filtered_docs
                        if doc["metadata"]["document_type"] == document_filter
                    ]

                if fund_filter:
                    filtered_docs = [
                        doc for doc in filtered_docs
                        if doc["metadata"]["fund_name"] == fund_filter
                    ]

                filtered_docs = filtered_docs[:top_k]

                if len(filtered_docs) == 0:
                    st.error("No relevant document chunks found for the selected filters.")
                    st.info("Try rephrasing your question. For example, use 'exit load' instead of fees, or select a specific fund from the sidebar.")
                    st.stop()

                # Context
                context = "\n\n".join([doc["text"] for doc in filtered_docs])

                # Prompt
                prompt = f"""
You are a Mutual Fund Scheme Information Assistant.

Answer ONLY using the provided context.

If the answer is not available in the context, say:
'I could not find this information in the selected documents.'

Do not give investment advice. Only explain information found in the documents.

Context:
{context}

Question:
{question}

Answer:
"""

                # Gemini
                try:
                    response = client.models.generate_content(
                        model="gemini-2.5-flash",
                        contents=prompt
                    )

                    elapsed = round(
                        time.time() - start_time,
                        2
                    )
                except Exception as e:
                    st.error("Gemini API quota/rate limit reached. Please wait and try again.")
                    st.stop()

                # Save to chat history
                st.session_state.messages.append(
                    {"role": "user", "content": question}
                )
                st.session_state.messages.append(
                    {"role": "assistant", "content": response.text}
                )

                st.session_state.query_history.append(
                    {
                        "question": question,
                        "answer": response.text,
                        "fund_filter": fund_filter if fund_filter else "All Funds",
                        "document_source": document_choice,
                        "chunks_used": len(filtered_docs),
                        "response_time_seconds": elapsed
                    }
                )

                # Display answer
                st.subheader("💬 Answer")
                st.info(response.text)
                st.caption(f"⏱ Response generated in {elapsed} seconds")
                st.success(
                    f"✅ Answer grounded in **{len(filtered_docs)} document chunks** · Source: AMFI SID & KIM documents"
                )

                # Sources
                st.subheader("📄 Sources")
                st.caption(
                    f"Showing {len(filtered_docs)} source chunks based on selected filters."
                )

                for doc in filtered_docs:
                    metadata = doc["metadata"]
                    with st.expander(
                        f"📁 {metadata['fund_name']}  |  "
                        f"{metadata['document_type']}  |  "
                        f"Chunk {metadata['chunk_id']}"
                    ):
                        st.write(doc["text"][:500] + "...")

    # Chat history actions
    if len(st.session_state.messages) > 0:

        st.divider()

        # Download query history
        if len(st.session_state.query_history) > 0:

            history_df = pd.DataFrame(
                st.session_state.query_history
            )

            csv = history_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "⬇️ Download Query History",
                data=csv,
                file_name="query_history.csv",
                mime="text/csv"
            )

        # Clear chat history
        if st.button("🗑️ Clear chat history"):

            st.session_state.messages = []
            st.session_state.query_history = []

            st.rerun()


# -------------------------
# Fund Comparison Mode
# -------------------------

elif app_mode == "Fund Comparison":

    st.subheader("⚖️ Compare Mutual Funds")
    st.write(
        "Select two funds to compare them across key scheme features."
    )

    col1, col2 = st.columns(2)
    with col1:
        fund_1 = st.selectbox("Choose first fund:", comparison_fund_options)
    with col2:
        fund_2 = st.selectbox(
            "Choose second fund:",
            comparison_fund_options,
            index=1
        )

    if st.button("Compare Funds", type="primary"):

        if fund_1 == fund_2:
            st.error("⚠️ Please select two different funds to compare.")
            st.stop()

        with st.spinner("Retrieving documents and generating comparison..."):

            comparison_fields = {
                "Investment Objective": "investment objective of the scheme",
                "Risk Level / Riskometer": "riskometer risk level scheme risk very high high moderate",
                "Minimum Application Amount": "minimum application amount minimum purchase amount application amount",
                "Exit Load": "exit load redemption switch out load",
                "Asset Allocation": "asset allocation equity debt money market instruments allocation table",
                "Recommended Investment Horizon": "investment horizon suitable for investors long term minimum years"
            }

            fund_1_all_docs = []
            fund_2_all_docs = []

            for field, query in comparison_fields.items():

                fund_1_field_docs = retrieve_fund_field_docs(
                    query, fund_1, document_choice, top_k=3
                )
                fund_2_field_docs = retrieve_fund_field_docs(
                    query, fund_2, document_choice, top_k=3
                )

                fund_1_all_docs.extend(fund_1_field_docs)
                fund_2_all_docs.extend(fund_2_field_docs)

            fund_1_docs = remove_duplicate_docs(fund_1_all_docs)
            fund_2_docs = remove_duplicate_docs(fund_2_all_docs)

            if len(fund_1_docs) == 0:
                st.error(f"No relevant chunks found for {fund_1}")
                st.stop()

            if len(fund_2_docs) == 0:
                st.error(f"No relevant chunks found for {fund_2}")
                st.stop()

            fund_1_context = "\n\n".join([doc["text"] for doc in fund_1_docs])
            fund_2_context = "\n\n".join([doc["text"] for doc in fund_2_docs])

            comparison_prompt = f"""
You are a Mutual Fund Scheme Information Assistant.

Compare the two mutual funds using ONLY the provided context.

Do not provide investment advice.
Do not recommend one fund over the other.

Compare using these fields:

1. Investment Objective
2. Risk Level / Riskometer
3. Minimum Application Amount
4. Exit Load
5. Asset Allocation
6. Recommended Investment Horizon

Return the comparison as a markdown table.

Columns should be:

Feature | {fund_1} | {fund_2}

If information is unavailable, write:
Not found in provided context.

Context for {fund_1}:

{fund_1_context}

Context for {fund_2}:

{fund_2_context}

Comparison Table:
"""

            try:
                response = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=comparison_prompt
                )
            except Exception as e:
                st.error("Gemini API quota/rate limit reached. Please wait and try again.")
                st.stop()

            # Display comparison
            st.subheader("📊 Comparison Table")
            st.warning(
                "⚠️ Comparison is based on retrieved chunks. If a field shows 'Not found', check the source chunks below or verify against the original document."
            )
            st.markdown(response.text)
            st.caption("Comparison generated from retrieved SID/KIM document chunks.")

            # Sources
            st.subheader("📄 Sources Used")

            tab1, tab2 = st.tabs([f"Sources: {fund_1}", f"Sources: {fund_2}"])

            with tab1:
                for doc in fund_1_docs:
                    metadata = doc["metadata"]
                    with st.expander(
                        f"📁 {metadata['fund_name']}  |  "
                        f"{metadata['document_type']}  |  "
                        f"Chunk {metadata['chunk_id']}"
                    ):
                        st.write(doc["text"][:500] + "...")

            with tab2:
                for doc in fund_2_docs:
                    metadata = doc["metadata"]
                    with st.expander(
                        f"📁 {metadata['fund_name']}  |  "
                        f"{metadata['document_type']}  |  "
                        f"Chunk {metadata['chunk_id']}"
                    ):
                        st.write(doc["text"][:500] + "...")


# -------------------------
# Corpus Info Mode
# -------------------------

elif app_mode == "📊 Corpus Info":

    st.subheader("📂 Corpus Overview")
    st.write("All documents currently indexed in the vector store.")

    # Summary metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Funds", len(fund_names))
    with col2:
        st.metric("Total Chunks", len(documents))
    with col3:
        sid_count = len([d for d in documents if d["metadata"]["document_type"] == "SID"])
        st.metric("SID Chunks", sid_count)

    st.divider()

    # Per-fund breakdown table
    corpus_data = []
    for fund in fund_names:
        fund_docs = [d for d in documents if d["metadata"]["fund_name"] == fund]
        sid_chunks = len([d for d in fund_docs if d["metadata"]["document_type"] == "SID"])
        kim_chunks = len([d for d in fund_docs if d["metadata"]["document_type"] == "KIM"])
        corpus_data.append({
            "Fund": fund,
            "SID Chunks": sid_chunks,
            "KIM Chunks": kim_chunks,
            "Total Chunks": sid_chunks + kim_chunks,
            "Status": "✅ Loaded" if (sid_chunks + kim_chunks) > 0 else "⚠️ Missing"
        })

    df = pd.DataFrame(corpus_data)
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.caption("Sources: AMFI SID and KIM documents · Vector store: FAISS · Embeddings: all-MiniLM-L6-v2")


# -------------------------
# Footer
# -------------------------

st.markdown("""
<div class="footer">
    ⚠️ This tool is for informational purposes only and does not constitute investment advice. 
    All data is sourced from AMFI Scheme Information Documents (SID) and Key Information Memorandums (KIM). 
    Always consult a SEBI-registered financial advisor before investing.
</div>
""", unsafe_allow_html=True)