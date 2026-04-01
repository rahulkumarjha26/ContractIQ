"""
ContractIQ — AI-Powered Legal Contract Analyzer
Main Streamlit application entry point.

Uses Groq (llama-3.3-70b-versatile) for all LLM tasks and
local sentence-transformers for embeddings (zero API cost).
"""

import io
import json
import logging
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# ─── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="⚖️ ContractIQ — AI Legal Contract Analyzer",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": "ContractIQ v1.0 — AI-Powered Legal Contract Analyzer powered by Groq",
    },
)

# ─── Logging ────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ─── Imports after page config ───────────────────────────────────────────────
from src.document_processor import LegalDocumentProcessor
from src.vector_store import LegalVectorStore
from src.contract_analyzer import ContractAnalyzer
from src.report_generator import ContractReportGenerator

# ─── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Import Inter font */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* Base reset */
html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* Global dark theme */
.stApp {
    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #0f172a 100%);
    min-height: 100vh;
}

/* Animated background particles */
.stApp::before {
    content: '';
    position: fixed;
    top: 0; left: 0; right: 0; bottom: 0;
    background:
        radial-gradient(circle at 20% 80%, rgba(59,130,246,0.08) 0%, transparent 50%),
        radial-gradient(circle at 80% 20%, rgba(139,92,246,0.08) 0%, transparent 50%),
        radial-gradient(circle at 50% 50%, rgba(16,185,129,0.04) 0%, transparent 70%);
    pointer-events: none;
    z-index: 0;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1e1b4b 100%) !important;
    border-right: 1px solid rgba(99,102,241,0.2) !important;
}
[data-testid="stSidebar"] * {
    color: #e2e8f0 !important;
}

/* Cards */
.metric-card {
    background: linear-gradient(135deg, rgba(30,41,59,0.9) 0%, rgba(15,23,42,0.9) 100%);
    border: 1px solid rgba(99,102,241,0.25);
    border-radius: 16px;
    padding: 20px;
    text-align: center;
    transition: all 0.3s ease;
    backdrop-filter: blur(10px);
}
.metric-card:hover {
    border-color: rgba(99,102,241,0.6);
    transform: translateY(-2px);
    box-shadow: 0 8px 32px rgba(99,102,241,0.2);
}

/* Risk cards */
.risk-card-high {
    background: linear-gradient(135deg, rgba(239,68,68,0.12) 0%, rgba(185,28,28,0.08) 100%);
    border-left: 4px solid #ef4444;
    border-radius: 8px;
    padding: 15px;
    margin: 8px 0;
}
.risk-card-medium {
    background: linear-gradient(135deg, rgba(245,158,11,0.12) 0%, rgba(180,83,9,0.08) 100%);
    border-left: 4px solid #f59e0b;
    border-radius: 8px;
    padding: 15px;
    margin: 8px 0;
}
.risk-card-low {
    background: linear-gradient(135deg, rgba(34,197,94,0.12) 0%, rgba(21,128,61,0.08) 100%);
    border-left: 4px solid #22c55e;
    border-radius: 8px;
    padding: 15px;
    margin: 8px 0;
}

/* Hero section */
.hero-container {
    text-align: center;
    padding: 60px 40px;
    background: linear-gradient(135deg, rgba(15,23,42,0.95) 0%, rgba(30,27,75,0.95) 100%);
    border-radius: 24px;
    border: 1px solid rgba(99,102,241,0.2);
    backdrop-filter: blur(20px);
    margin-bottom: 30px;
}
.hero-title {
    font-size: 3.5rem;
    font-weight: 800;
    background: linear-gradient(135deg, #818cf8 0%, #60a5fa 50%, #34d399 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 12px;
    line-height: 1.1;
}
.hero-subtitle {
    font-size: 1.3rem;
    color: #94a3b8;
    margin-bottom: 30px;
    font-weight: 400;
}

/* Feature cards */
.feature-card {
    background: linear-gradient(135deg, rgba(30,41,59,0.8) 0%, rgba(15,23,42,0.8) 100%);
    border: 1px solid rgba(99,102,241,0.2);
    border-radius: 16px;
    padding: 28px 20px;
    text-align: center;
    transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
    backdrop-filter: blur(10px);
    cursor: default;
}
.feature-card:hover {
    border-color: rgba(99,102,241,0.6);
    transform: translateY(-6px) scale(1.01);
    box-shadow: 0 20px 60px rgba(99,102,241,0.2);
    background: linear-gradient(135deg, rgba(30,41,59,0.95) 0%, rgba(15,23,42,0.95) 100%);
}
.feature-icon {
    font-size: 2.5rem;
    margin-bottom: 12px;
    display: block;
}
.feature-title {
    font-size: 1rem;
    font-weight: 700;
    color: #e2e8f0;
    margin-bottom: 8px;
}
.feature-desc {
    font-size: 0.82rem;
    color: #64748b;
    line-height: 1.6;
}

/* Clause status badges */
.clause-present { color: #22c55e; font-weight: 600; }
.clause-flagged  { color: #f59e0b; font-weight: 600; }
.clause-missing  { color: #ef4444; font-weight: 600; }

/* Progress steps */
.step-done     { color: #22c55e; }
.step-active   { color: #60a5fa; animation: pulse 1.5s infinite; }
.step-pending  { color: #475569; }

@keyframes pulse {
    0%, 100% { opacity: 1; }
    50%       { opacity: 0.4; }
}

/* Override Streamlit defaults */
.stButton > button {
    background: linear-gradient(135deg, #4f46e5 0%, #6366f1 100%);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    font-family: 'Inter', sans-serif;
    transition: all 0.3s ease;
    box-shadow: 0 4px 15px rgba(99,102,241,0.3);
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 25px rgba(99,102,241,0.4);
    background: linear-gradient(135deg, #4338ca 0%, #4f46e5 100%);
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: rgba(15,23,42,0.8) !important;
    border-radius: 12px;
    padding: 4px;
    gap: 4px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px !important;
    color: #94a3b8 !important;
    font-weight: 500;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #4f46e5 0%, #6366f1 100%) !important;
    color: white !important;
}

/* Chat */
[data-testid="stChatMessage"] {
    background: rgba(30,41,59,0.6) !important;
    border: 1px solid rgba(99,102,241,0.15) !important;
    border-radius: 12px !important;
    backdrop-filter: blur(10px);
}

/* Disclaimer banner */
.disclaimer-banner {
    background: linear-gradient(90deg, rgba(239,68,68,0.1) 0%, rgba(245,158,11,0.1) 100%);
    border: 1px solid rgba(239,68,68,0.3);
    border-radius: 10px;
    padding: 12px 16px;
    color: #fca5a5;
    font-size: 0.8rem;
    text-align: center;
    margin: 10px 0;
}

/* Contract overview */
.contract-overview {
    background: linear-gradient(135deg, rgba(30,41,59,0.95) 0%, rgba(15,23,42,0.95) 100%);
    border: 1px solid rgba(99,102,241,0.25);
    border-radius: 20px;
    padding: 30px;
    margin-bottom: 20px;
    backdrop-filter: blur(20px);
}

/* Risk score gauge */
.risk-gauge {
    font-size: 4rem;
    font-weight: 800;
    text-align: center;
    padding: 20px;
    border-radius: 50%;
    width: 120px;
    height: 120px;
    display: flex;
    align-items: center;
    justify-content: center;
    margin: 0 auto;
}
.risk-low    { background: rgba(34,197,94,0.2);  color: #22c55e; border: 3px solid #22c55e; }
.risk-medium { background: rgba(245,158,11,0.2); color: #f59e0b; border: 3px solid #f59e0b; }
.risk-high   { background: rgba(239,68,68,0.2);  color: #ef4444; border: 3px solid #ef4444; }

/* Scrollbar */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #0f172a; }
::-webkit-scrollbar-thumb { background: #334155; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #4f46e5; }
</style>
""", unsafe_allow_html=True)


# ─── Session State ──────────────────────────────────────────────────────────
def _init_session_state() -> None:
    defaults = {
        "documents": {},          # filename → processed data
        "current_analysis": {},   # current contract analysis results
        "chat_history": [],       # Q&A messages [{role, content, meta}]
        "vector_stores": {},      # filename → collection_name
        "analysis_complete": False,
        "comparison_mode": False,
        "analysis_results": {},   # detailed per-file analysis
    }
    for key, default in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = default


_init_session_state()


# ─── Cached resource loaders ─────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading AI models…")
def _get_vector_store() -> LegalVectorStore:
    persist_dir = os.getenv("CHROMA_PERSIST_DIR", "./chroma_legal_db")
    return LegalVectorStore(persist_directory=persist_dir)


@st.cache_resource(show_spinner=False)
def _get_doc_processor() -> LegalDocumentProcessor:
    return LegalDocumentProcessor()


@st.cache_resource(show_spinner=False)
def _get_analyzer(groq_api_key: str) -> ContractAnalyzer:
    return ContractAnalyzer(groq_api_key=groq_api_key)


@st.cache_resource(show_spinner=False)
def _get_report_generator() -> ContractReportGenerator:
    return ContractReportGenerator()


# ─── Helpers ────────────────────────────────────────────────────────────────
def _disclaimer_html() -> str:
    return (
        '<div class="disclaimer-banner">'
        "⚠️ <strong>AI Analysis Only</strong> — ContractIQ is not a law firm. "
        "This analysis does not constitute legal advice. "
        "Always consult a qualified legal professional before taking action."
        "</div>"
    )


def _risk_colour(score: float) -> str:
    if score <= 3:
        return "#22c55e"
    elif score <= 6:
        return "#f59e0b"
    return "#ef4444"


def _risk_label(score: float) -> str:
    if score <= 3:
        return "🟢 LOW RISK"
    elif score <= 6:
        return "🟡 MEDIUM RISK"
    return "🔴 HIGH RISK"


def _risk_class(score: float) -> str:
    if score <= 3:
        return "risk-low"
    elif score <= 6:
        return "risk-medium"
    return "risk-high"


# ─── SIDEBAR ────────────────────────────────────────────────────────────────
def _render_sidebar() -> tuple:
    """Render sidebar and return (uploaded_files, options)."""
    with st.sidebar:
        st.markdown("""
        <div style="text-align:center; padding: 15px 0 20px 0;">
            <div style="font-size:2.5rem; margin-bottom:5px;">⚖️</div>
            <div style="font-size:1.4rem; font-weight:800;
                        background:linear-gradient(135deg,#818cf8,#60a5fa);
                        -webkit-background-clip:text; -webkit-text-fill-color:transparent;">
                ContractIQ
            </div>
            <div style="font-size:0.75rem; color:#64748b; margin-top:4px;">
                AI Legal Contract Analyzer
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.divider()

        # API Key
        groq_key = os.getenv("GROQ_API_KEY", "")
        if not groq_key:
            groq_key = st.text_input(
                "🔑 Groq API Key",
                type="password",
                placeholder="gsk_...",
                help="Get your free API key at console.groq.com",
            )

        st.markdown("#### 📤 Upload Contracts")
        uploaded_files = st.file_uploader(
            "Upload PDF(s)",
            type=["pdf"],
            accept_multiple_files=True,
            label_visibility="collapsed",
            key="file_uploader",
        )

        if uploaded_files and len(uploaded_files) > 2:
            st.warning("Maximum 2 contracts at a time (for comparison).")
            uploaded_files = uploaded_files[:2]

        col1, col2 = st.columns(2)
        with col1:
            analyze_btn = st.button("📋 Analyze", type="primary", use_container_width=True)
        with col2:
            compare_btn = st.button(
                "🔄 Compare",
                use_container_width=True,
                disabled=(not uploaded_files or len(uploaded_files) < 2),
            )

        clear_btn = st.button("🗑️ Clear", use_container_width=True)

        st.divider()

        st.markdown("#### ⚙️ Analysis Options")
        include_risks = st.checkbox("🚨 Risk Analysis", value=True)
        gen_report = st.checkbox("📊 Downloadable Report", value=True)
        indian_law = st.checkbox("🇮🇳 Indian Law Check", value=True)
        contract_hint = st.selectbox(
            "Contract Type Hint",
            ["Auto-detect", "NDA", "Employment", "Service", "Rental", "Vendor", "Other"],
        )

        st.divider()

        # Mini chat input in sidebar
        st.markdown("#### 💬 Ask the Contract")
        sidebar_question = st.text_input(
            "Question",
            placeholder="e.g. What is the notice period?",
            label_visibility="collapsed",
            key="sidebar_q",
        )
        sidebar_ask_btn = st.button("Ask →", key="sidebar_ask_btn", use_container_width=True)

        # Show mini chat history
        if st.session_state.chat_history:
            st.markdown("**Recent Q&A:**")
            for msg in st.session_state.chat_history[-2:]:
                if msg["role"] == "user":
                    st.markdown(f"🧑 _{msg['content'][:60]}…_")
                else:
                    st.markdown(f"🤖 _{msg['content'][:80]}…_")

        st.divider()
        st.markdown(_disclaimer_html(), unsafe_allow_html=True)
        st.markdown(
            "<div style='text-align:center; color:#334155; font-size:0.7rem; margin-top:8px;'>"
            "Powered by Groq · LangChain · ChromaDB"
            "</div>",
            unsafe_allow_html=True,
        )

    options = {
        "groq_key": groq_key,
        "include_risks": include_risks,
        "gen_report": gen_report,
        "indian_law": indian_law,
        "contract_hint": contract_hint,
        "sidebar_question": sidebar_question,
        "sidebar_ask_btn": sidebar_ask_btn,
    }
    return uploaded_files, analyze_btn, compare_btn, clear_btn, options


# ─── HERO PAGE ──────────────────────────────────────────────────────────────
def _render_hero() -> None:
    st.markdown("""
    <div class="hero-container">
        <div class="hero-title">⚖️ ContractIQ</div>
        <div class="hero-subtitle">AI-Powered Legal Contract Analysis for Indian Businesses</div>
        <div style="color:#475569; font-size:0.9rem; margin-bottom:10px;">
            Upload a legal contract and get instant AI-driven insights in seconds
        </div>
    </div>
    """, unsafe_allow_html=True)

    cols = st.columns(4)
    features = [
        ("📋", "Clause Extraction", "Auto-detects & classifies 20+ standard legal clause types with references"),
        ("🚨", "Risk Detection", "Flags HIGH/MEDIUM/LOW risks with Indian law compliance checks"),
        ("💬", "Contract Q&A", "Ask any natural language question — get cited answers with confidence scores"),
        ("📊", "Compare Contracts", "Side-by-side clause comparison of two contracts with recommendations"),
    ]
    for col, (icon, title, desc) in zip(cols, features):
        with col:
            st.markdown(f"""
            <div class="feature-card">
                <span class="feature-icon">{icon}</span>
                <div class="feature-title">{title}</div>
                <div class="feature-desc">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("""
        <div style="background:rgba(30,41,59,0.7); border:1px solid rgba(99,102,241,0.2);
                    border-radius:16px; padding:24px;">
            <div style="font-size:1rem; font-weight:700; color:#818cf8; margin-bottom:12px;">
                📂 Supported Contract Types
            </div>
            <div style="color:#94a3b8; font-size:0.85rem; line-height:2;">
                ✅ Non-Disclosure Agreements (NDAs)<br>
                ✅ Employment Agreements<br>
                ✅ Service Agreements<br>
                ✅ Rental / Lease Agreements<br>
                ✅ Vendor Contracts<br>
                ✅ Consulting Agreements<br>
                ✅ Partnership Agreements
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col_b:
        st.markdown("""
        <div style="background:rgba(30,41,59,0.7); border:1px solid rgba(99,102,241,0.2);
                    border-radius:16px; padding:24px;">
            <div style="font-size:1rem; font-weight:700; color:#60a5fa; margin-bottom:12px;">
                🇮🇳 Indian Law Coverage
            </div>
            <div style="color:#94a3b8; font-size:0.85rem; line-height:2;">
                📚 Indian Contract Act, 1872<br>
                📚 IT Act, 2000 (data protection)<br>
                📚 GST implications in payment clauses<br>
                📚 Labour law compliance checks<br>
                📚 Non-compete enforceability<br>
                📚 Arbitration Act considerations<br>
                📚 Limitation Act, 1963
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(_disclaimer_html(), unsafe_allow_html=True)


# ─── ANALYSIS PROGRESS ──────────────────────────────────────────────────────
def _run_analysis(
    uploaded_files: list,
    options: dict,
    vector_store: LegalVectorStore,
    doc_processor: LegalDocumentProcessor,
    analyzer: ContractAnalyzer,
    report_gen: ContractReportGenerator,
) -> None:
    """Run the full analysis pipeline with a live progress display."""
    steps = [
        "📄 Extracting document text",
        "🔍 Identifying & splitting clauses",
        "⚖️ Classifying clause types",
        "🚨 Analyzing risks",
        "📝 Generating summary report",
        "📊 Building PDF report",
        "🗄️ Indexing vector store",
    ]

    progress_placeholder = st.empty()
    status_placeholder = st.empty()

    def _update_progress(current_step: int, message: str = "") -> None:
        with progress_placeholder.container():
            st.markdown("### 🔄 Analyzing Contract…")
            progress = (current_step) / len(steps)
            st.progress(progress)
            lines = []
            for i, step in enumerate(steps):
                if i < current_step:
                    lines.append(f'<span class="step-done">✅ {step}</span>')
                elif i == current_step:
                    lines.append(f'<span class="step-active">⏳ {step}…</span>')
                else:
                    lines.append(f'<span class="step-pending">○ {step}</span>')
            st.markdown(
                "<div style='font-size:0.9rem; line-height:2;'>"
                + "<br>".join(lines) + "</div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                "<div style='color:#64748b; font-size:0.8rem; margin-top:6px;'>"
                "⏱️ Estimated time: ~30-60 seconds per contract"
                "</div>",
                unsafe_allow_html=True,
            )
            if message:
                status_placeholder.info(f"ℹ️ {message}")

    for uploaded_file in uploaded_files:
        filename = uploaded_file.name
        _update_progress(0)

        try:
            # Step 1: Extract text
            _update_progress(0, f"Extracting text from '{filename}'…")
            uploaded_file.seek(0)
            extracted = doc_processor.extract_text_from_pdf(uploaded_file)
            full_text = extracted["full_text"]
            pdf_metadata = extracted["metadata"]

            if not full_text.strip():
                st.error(f"❌ Could not extract text from '{filename}'. It may be a scanned/image PDF.")
                continue

            st.session_state.documents[filename] = extracted

            # Step 2: Section splitting
            _update_progress(1, "Identifying legal sections…")
            sections = doc_processor.split_into_sections(full_text)

            # Step 3: Classify clauses
            _update_progress(2, f"Classifying {len(sections)} sections…")
            classified = analyzer.classify_clauses(sections)

            # Step 4: Risk analysis
            _update_progress(3)
            risks = []
            if options["include_risks"]:
                risks = analyzer.analyze_risks(classified)

            # Step 5: Summary
            _update_progress(4)
            metadata = analyzer.extract_key_metadata(full_text)
            summary = analyzer.generate_summary_report(metadata, classified, risks)

            # Step 6: PDF report
            _update_progress(5)
            pdf_bytes = b""
            if options["gen_report"]:
                try:
                    pdf_bytes = report_gen.generate_pdf_report(summary, risks, metadata)
                except Exception as e:
                    logger.error("PDF generation error: %s", e)
                    pdf_bytes = b""

            # Step 7: Vector store
            _update_progress(6, "Building semantic search index…")
            lc_docs = doc_processor.create_langchain_documents(classified)
            collection_name = vector_store.build_collection_name(filename)
            vector_store.create_index(lc_docs, collection_name)
            st.session_state.vector_stores[filename] = collection_name

            # Store results
            st.session_state.analysis_results[filename] = {
                "metadata": metadata,
                "pdf_metadata": pdf_metadata,
                "sections": classified,
                "risks": risks,
                "summary": summary,
                "pdf_bytes": pdf_bytes,
                "full_text": full_text,
                "collection_name": collection_name,
            }
            st.session_state.current_analysis = st.session_state.analysis_results[filename]

        except ValueError as exc:
            st.error(f"❌ {exc}")
            logger.error("Analysis error for '%s': %s", filename, exc)
            continue
        except Exception as exc:
            st.error(f"❌ Unexpected error analysing '{filename}': {exc}")
            logger.exception("Unexpected error:")
            continue

    progress_placeholder.empty()
    status_placeholder.empty()

    if st.session_state.analysis_results:
        st.session_state.analysis_complete = True
        st.success("✅ Analysis complete!")
        st.rerun()


# ─── ANALYSIS RESULTS DISPLAY ────────────────────────────────────────────────
def _render_analysis(analysis: dict, filename: str, analyzer: ContractAnalyzer, vector_store: LegalVectorStore) -> None:
    metadata = analysis["metadata"]
    summary = analysis["summary"]
    risks = analysis["risks"]
    classified = analysis["sections"]
    pdf_bytes = analysis["pdf_bytes"]
    collection_name = analysis["collection_name"]

    # ── Row 1: Contract Overview ────────────────────────────────────────────
    st.markdown(f"""
    <div class="contract-overview">
        <div style="display:flex; align-items:center; gap:12px; margin-bottom:20px;">
            <span style="font-size:2rem;">📄</span>
            <div>
                <div style="font-size:1.4rem; font-weight:800; color:#e2e8f0;">
                    {metadata.get('contract_type', 'Legal Agreement')}
                </div>
                <div style="color:#64748b; font-size:0.85rem;">{filename}</div>
            </div>
            <div style="margin-left:auto;">
                <span style="background:rgba(99,102,241,0.2); color:#818cf8;
                             padding:4px 12px; border-radius:20px; font-size:0.8rem; font-weight:600;">
                    {metadata.get('execution_status', 'Unknown').upper()}
                </span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Risk score + metadata in columns
    col_meta, col_score = st.columns([3, 1])

    with col_meta:
        parties = metadata.get("parties", [])
        if parties:
            party_str = " · ".join(
                f"**{p.get('role', 'Party')}:** {p.get('name', 'Unknown')}"
                for p in parties[:3]
            )
            st.markdown(f"👥 {party_str}")

        info_cols = st.columns(4)
        fields = [
            ("📅 Effective", metadata.get("effective_date", "N/A")),
            ("⏰ Expires", metadata.get("expiry_date", "N/A")),
            ("🏛️ Law", metadata.get("governing_law", "N/A")),
            ("💰 Value", metadata.get("contract_value", "N/A")),
        ]
        for col, (label, value) in zip(info_cols, fields):
            with col:
                st.markdown(f"""
                <div class="metric-card">
                    <div style="font-size:0.7rem; color:#64748b; margin-bottom:4px;">{label}</div>
                    <div style="font-size:0.85rem; font-weight:600; color:#e2e8f0;">{value or 'N/A'}</div>
                </div>
                """, unsafe_allow_html=True)

    with col_score:
        risk_score = float(summary.get("overall_risk_score", 5.0))
        rc = _risk_class(risk_score)
        rl = _risk_label(risk_score)
        st.markdown(f"""
        <div style="text-align:center; padding:20px;">
            <div style="font-size:0.8rem; color:#64748b; margin-bottom:10px;">RISK SCORE</div>
            <div class="risk-gauge {rc}">{risk_score:.1f}</div>
            <div style="font-size:0.75rem; color:#94a3b8; margin-top:10px;">{rl}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Row 2: Risk Summary Metrics ─────────────────────────────────────────
    rs = summary.get("risk_summary", {})
    col_h, col_m, col_l, col_t = st.columns(4)
    for col, (color, label, count) in zip(
        [col_h, col_m, col_l, col_t],
        [
            ("#ef4444", "🔴 High Risks", rs.get("high_risks", 0)),
            ("#f59e0b", "🟡 Medium Risks", rs.get("medium_risks", 0)),
            ("#22c55e", "🟢 Low Risks", rs.get("low_risks", 0)),
            ("#818cf8", "📊 Total Risks", rs.get("total_risks", len(risks))),
        ],
    ):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div style="font-size:0.75rem; color:#64748b; margin-bottom:8px;">{label}</div>
                <div style="font-size:3rem; font-weight:800; color:{color};">{count}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Row 3: Clause Map ───────────────────────────────────────────────────
    st.markdown("### 🗺️ Clause Coverage Map")
    EXPECTED_CLAUSES = [
        "DEFINITIONS", "SCOPE_OF_WORK", "PAYMENT_TERMS", "CONFIDENTIALITY",
        "INTELLECTUAL_PROPERTY", "TERMINATION", "INDEMNIFICATION", "LIABILITY_LIMITATION",
        "NON_COMPETE", "NON_SOLICITATION", "DISPUTE_RESOLUTION", "FORCE_MAJEURE",
        "GOVERNING_LAW", "REPRESENTATIONS_WARRANTIES", "DATA_PROTECTION",
        "INSURANCE", "AMENDMENT", "ASSIGNMENT", "NOTICES", "GENERAL_PROVISIONS",
    ]

    found_types = {s.get("clause_type", "OTHER") for s in classified}
    risky_types = {r.get("section_reference", "").split("—")[0].strip() for r in risks}

    clause_cols = st.columns(5)
    for i, ct in enumerate(EXPECTED_CLAUSES):
        with clause_cols[i % 5]:
            label = ct.replace("_", " ").title()
            if ct in found_types:
                is_risky = any(ct in s.get("clause_type", "") for s in classified
                               for r in risks if r.get("section_reference", "") == s.get("section_id", ""))
                if is_risky:
                    icon, css = "⚠️", "clause-flagged"
                    tip = "Flagged"
                else:
                    icon, css = "✅", "clause-present"
                    tip = "Present"
            else:
                icon, css = "❌", "clause-missing"
                tip = "Missing"
            st.markdown(f"""
            <div style="background:rgba(30,41,59,0.7); border:1px solid rgba(99,102,241,0.15);
                        border-radius:8px; padding:10px 8px; text-align:center; margin-bottom:6px;">
                <div style="font-size:1.2rem;">{icon}</div>
                <div class="{css}" style="font-size:0.68rem;">{label}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Row 4: Detailed Analysis Tabs ──────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📋 All Clauses",
        "🚨 Risk Analysis",
        "📝 Executive Summary",
        "💰 Financial Terms",
        "✅ Obligations",
        "🎯 Negotiation Points",
    ])

    with tab1:
        st.markdown("#### Identified Clauses")
        for sec in classified:
            ct = sec.get("clause_type", "OTHER")
            with st.expander(f"**{ct.replace('_', ' ').title()}** — {sec['section_title'][:80]}"):
                col_a, col_b = st.columns([3, 1])
                with col_a:
                    st.markdown(sec["section_text"][:1500])
                with col_b:
                    st.markdown(f"**Section ID:** `{sec['section_id']}`")
                    st.markdown(f"**Type:** `{sec['section_type']}`")
                    st.markdown(f"**Words:** {sec['word_count']}")

    with tab2:
        if risks:
            order = {"🔴 HIGH": 0, "🟡 MEDIUM": 1, "🟢 LOW": 2}
            sorted_risks = sorted(risks, key=lambda r: order.get(r.get("severity", "🟢 LOW"), 2))
            for risk in sorted_risks:
                sev = risk.get("severity", "🟢 LOW")
                if "HIGH" in sev:
                    card_css = "risk-card-high"
                elif "MEDIUM" in sev:
                    card_css = "risk-card-medium"
                else:
                    card_css = "risk-card-low"

                spec_text = risk.get("specific_text", "")
                legal_ref = risk.get("legal_reference", "")
                st.markdown(f"""
                <div class="{card_css}">
                    <div style="display:flex; justify-content:space-between; margin-bottom:8px;">
                        <span style="font-weight:700; font-size:0.9rem;">{sev} &nbsp;|&nbsp; {risk.get('risk_type','')}</span>
                        <span style="color:#64748b; font-size:0.75rem;">📍 {risk.get('section_reference','')}</span>
                    </div>
                    <div style="color:#e2e8f0; font-size:0.85rem; margin-bottom:8px;">{risk.get('description','')}</div>
                    {"<div style='background:rgba(0,0,0,0.2); padding:8px; border-radius:6px; font-size:0.8rem; color:#94a3b8; margin-bottom:8px; font-style:italic;'>" + spec_text + "</div>" if spec_text else ""}
                    <div style="color:#60a5fa; font-size:0.82rem; margin-bottom:4px;">💡 {risk.get('recommendation','')}</div>
                    {"<div style='color:#a78bfa; font-size:0.75rem;'>📚 " + legal_ref + "</div>" if legal_ref else ""}
                </div>
                """, unsafe_allow_html=True)
        else:
            st.success("✅ No significant risks identified in this contract!")

    with tab3:
        exec_summary = summary.get("executive_summary", "")
        if exec_summary:
            st.markdown(f"""
            <div style="background:rgba(30,41,59,0.7); border:1px solid rgba(99,102,241,0.2);
                        border-radius:12px; padding:24px;">
                <div style="color:#e2e8f0; font-size:0.95rem; line-height:1.8;">{exec_summary}</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        key_terms = summary.get("key_terms", [])
        if key_terms:
            st.markdown("#### 🔑 Key Terms")
            for kt in key_terms:
                st.markdown(f"- **{kt.get('term', '')}** ({kt.get('section_ref', '')}): {kt.get('details', '')}")

    with tab4:
        fin = summary.get("financial_summary", {})
        fin_data = {
            "Category": ["Contract Value", "Payment Schedule", "Penalties / Damages"],
            "Details": [
                fin.get("total_value", "Not specified"),
                fin.get("payment_schedule", "Not specified"),
                fin.get("penalties", "Not specified"),
            ],
        }
        st.dataframe(pd.DataFrame(fin_data), use_container_width=True, hide_index=True)

        dates = summary.get("key_dates_deadlines", [])
        if dates:
            st.markdown("#### 📅 Key Dates")
            dates_df = pd.DataFrame(dates)
            st.dataframe(dates_df, use_container_width=True, hide_index=True)

    with tab5:
        parties = metadata.get("parties", [])
        party_a_name = parties[0].get("name", "Party A") if len(parties) > 0 else "Party A"
        party_b_name = parties[1].get("name", "Party B") if len(parties) > 1 else "Party B"

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown(f"**{party_a_name} Obligations**")
            for i, ob in enumerate(summary.get("obligations_party_a", []), 1):
                st.markdown(f"{i}. {ob}")
        with col_b:
            st.markdown(f"**{party_b_name} Obligations**")
            for i, ob in enumerate(summary.get("obligations_party_b", []), 1):
                st.markdown(f"{i}. {ob}")

    with tab6:
        points = summary.get("negotiation_points", [])
        if points:
            for i, pt in enumerate(points, 1):
                st.markdown(f"""
                <div style="background:rgba(99,102,241,0.08); border-left:3px solid #818cf8;
                            border-radius:0 8px 8px 0; padding:12px 16px; margin-bottom:8px;">
                    <span style="color:#818cf8; font-weight:700;">#{i}</span>
                    <span style="color:#e2e8f0; margin-left:8px;">{pt}</span>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No specific negotiation points generated.")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Row 5: Q&A Chat ─────────────────────────────────────────────────────
    st.markdown("### 💬 Contract Q&A")
    st.markdown(_disclaimer_html(), unsafe_allow_html=True)

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and "meta" in msg:
                meta = msg["meta"]
                if meta.get("source_sections"):
                    st.caption(f"📍 Sources: {', '.join(meta['source_sections'])}")
                if meta.get("confidence"):
                    c_map = {"HIGH": "🟢", "MEDIUM": "🟡", "LOW": "🔴"}
                    st.caption(f"{c_map.get(meta['confidence'], '')} Confidence: {meta['confidence']}")

    # Chat input
    if question := st.chat_input("Ask anything about this contract…"):
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching contract…"):
                relevant_docs = vector_store.query(collection_name, question, k=5)
                result = analyzer.answer_question(question, relevant_docs, metadata)

            answer_text = result.get("answer", "No answer found.")
            legal_note = result.get("legal_note", "")
            full_response = f"{answer_text}\n\n---\n*{legal_note}*"
            st.markdown(full_response)

            conf = result.get("confidence", "LOW")
            srcs = result.get("source_sections", [])
            if srcs:
                st.caption(f"📍 Sources: {', '.join(srcs)}")
            c_map = {"HIGH": "🟢", "MEDIUM": "🟡", "LOW": "🔴"}
            st.caption(f"{c_map.get(conf, '')} Confidence: {conf}")

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": full_response,
            "meta": {"confidence": result.get("confidence"), "source_sections": result.get("source_sections", [])},
        })

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Row 6: Download Section ─────────────────────────────────────────────
    st.markdown("### 📥 Download Reports")
    dl1, dl2, dl3 = st.columns(3)

    with dl1:
        if pdf_bytes:
            st.download_button(
                "📥 Full Report (PDF)",
                data=pdf_bytes,
                file_name=f"ContractIQ_Report_{filename.replace('.pdf', '')}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

    with dl2:
        if risks:
            risk_df = pd.DataFrame(risks)
            csv_bytes = risk_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "📥 Risk Summary (CSV)",
                data=csv_bytes,
                file_name=f"ContractIQ_Risks_{filename.replace('.pdf', '')}.csv",
                mime="text/csv",
                use_container_width=True,
            )

    with dl3:
        json_data = json.dumps(
            {
                "metadata": metadata,
                "summary": {k: v for k, v in summary.items() if k != "pdf_bytes"},
                "risks": risks,
                "sections": [
                    {k: v for k, v in s.items() if k != "section_text"}
                    for s in classified
                ],
            },
            indent=2,
            default=str,
        ).encode("utf-8")
        st.download_button(
            "📥 Raw Analysis (JSON)",
            data=json_data,
            file_name=f"ContractIQ_Analysis_{filename.replace('.pdf', '')}.json",
            mime="application/json",
            use_container_width=True,
        )

    st.markdown(_disclaimer_html(), unsafe_allow_html=True)


# ─── COMPARISON MODE ─────────────────────────────────────────────────────────
def _render_comparison(
    filenames: list,
    analysis_results: dict,
    analyzer: ContractAnalyzer,
) -> None:
    if len(filenames) < 2:
        st.warning("Please upload 2 contracts to use comparison mode.")
        return

    fn1, fn2 = filenames[0], filenames[1]
    a1 = analysis_results.get(fn1, {})
    a2 = analysis_results.get(fn2, {})

    if not a1 or not a2:
        st.warning("Both contracts must be analysed first. Click '📋 Analyze'.")
        return

    st.markdown("### 🔄 Contract Comparison")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"**📄 {fn1}**")
        st.markdown(f"Type: `{a1['metadata'].get('contract_type', 'N/A')}`")
        rs1 = a1["summary"].get("risk_summary", {})
        st.markdown(f"Risks: 🔴{rs1.get('high_risks', 0)} 🟡{rs1.get('medium_risks', 0)} 🟢{rs1.get('low_risks', 0)}")
        score1 = a1["summary"].get("overall_risk_score", 5.0)
        st.metric("Risk Score", f"{score1}/10")
    with col2:
        st.markdown(f"**📄 {fn2}**")
        st.markdown(f"Type: `{a2['metadata'].get('contract_type', 'N/A')}`")
        rs2 = a2["summary"].get("risk_summary", {})
        st.markdown(f"Risks: 🔴{rs2.get('high_risks', 0)} 🟡{rs2.get('medium_risks', 0)} 🟢{rs2.get('low_risks', 0)}")
        score2 = a2["summary"].get("overall_risk_score", 5.0)
        st.metric("Risk Score", f"{score2}/10", delta=f"{score2 - score1:.1f} vs {fn1}")

    st.divider()
    with st.spinner("🤔 Comparing contracts…"):
        comparison = analyzer.compare_contracts(
            a1["sections"], a2["sections"], fn1, fn2
        )

    # Overall
    st.markdown("#### 📊 Overall Comparison")
    st.info(comparison.get("overall_comparison", "Analysis complete."))

    cmp_tab1, cmp_tab2, cmp_tab3, cmp_tab4 = st.tabs([
        "🤝 Common Clauses",
        "🔑 Key Differences",
        f"📄 Only in {fn1[:20]}",
        f"📄 Only in {fn2[:20]}",
    ])

    with cmp_tab1:
        for cc in comparison.get("common_clauses", []):
            with st.expander(f"**{cc.get('clause_type', '')}**"):
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown(f"**{fn1}:**\n\n{cc.get('doc1_summary', '')}")
                with c2:
                    st.markdown(f"**{fn2}:**\n\n{cc.get('doc2_summary', '')}")

    with cmp_tab2:
        diffs = comparison.get("key_differences", [])
        if diffs:
            diff_data = []
            for d in diffs:
                diff_data.append({
                    "Clause": d.get("clause_type", ""),
                    "Aspect": d.get("aspect", ""),
                    f"{fn1[:15]}": d.get("doc1_position", ""),
                    f"{fn2[:15]}": d.get("doc2_position", ""),
                    "Better": d.get("which_is_better", ""),
                    "Recommendation": d.get("recommendation", ""),
                })
            st.dataframe(pd.DataFrame(diff_data), use_container_width=True, hide_index=True)
        else:
            st.info("No significant differences identified.")

    with cmp_tab3:
        only1 = comparison.get("only_in_doc1", [])
        if only1:
            for item in only1:
                st.markdown(f"- **{item.get('clause_type', '')}**: {item.get('summary', '')}")
        else:
            st.info("No unique clauses found.")

    with cmp_tab4:
        only2 = comparison.get("only_in_doc2", [])
        if only2:
            for item in only2:
                st.markdown(f"- **{item.get('clause_type', '')}**: {item.get('summary', '')}")
        else:
            st.info("No unique clauses found.")

    st.markdown(_disclaimer_html(), unsafe_allow_html=True)


# ─── MAIN ────────────────────────────────────────────────────────────────────
def main() -> None:
    uploaded_files, analyze_btn, compare_btn, clear_btn, options = _render_sidebar()

    groq_key = options["groq_key"]

    # Clear state
    if clear_btn:
        for key in ["documents", "current_analysis", "chat_history",
                    "vector_stores", "analysis_complete", "comparison_mode", "analysis_results"]:
            if key in st.session_state:
                del st.session_state[key]
        _init_session_state()
        st.rerun()

    # Validate API key
    if not groq_key:
        _render_hero()
        st.warning("⚠️ Please set your GROQ_API_KEY in the .env file or enter it in the sidebar.")
        return

    # Load shared resources
    vector_store = _get_vector_store()
    doc_processor = _get_doc_processor()
    analyzer = _get_analyzer(groq_key)
    report_gen = _get_report_generator()

    # Handle sidebar question
    if options["sidebar_ask_btn"] and options["sidebar_question"] and st.session_state.analysis_complete:
        current_fn = list(st.session_state.analysis_results.keys())[0]
        current = st.session_state.analysis_results[current_fn]
        st.session_state.chat_history.append({
            "role": "user",
            "content": options["sidebar_question"],
        })
        relevant_docs = vector_store.query(current["collection_name"], options["sidebar_question"], k=5)
        result = analyzer.answer_question(options["sidebar_question"], relevant_docs, current["metadata"])
        legal_note = result.get("legal_note", "")
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": f"{result.get('answer', '')}\n\n---\n*{legal_note}*",
            "meta": {"confidence": result.get("confidence"), "source_sections": result.get("source_sections", [])},
        })
        st.rerun()

    # ── Compare mode ────────────────────────────────────────────────────────
    if compare_btn and uploaded_files and len(uploaded_files) >= 2:
        st.session_state.comparison_mode = True
        if not all(f.name in st.session_state.analysis_results for f in uploaded_files):
            with st.spinner("Running analysis on both contracts first…"):
                _run_analysis(uploaded_files, options, vector_store, doc_processor, analyzer, report_gen)

    # ── Analyze mode ────────────────────────────────────────────────────────
    if analyze_btn and uploaded_files:
        st.session_state.comparison_mode = False
        st.session_state.analysis_complete = False
        _run_analysis(uploaded_files, options, vector_store, doc_processor, analyzer, report_gen)

    # ── Show results ────────────────────────────────────────────────────────
    if st.session_state.analysis_complete and st.session_state.analysis_results:
        if st.session_state.comparison_mode and uploaded_files and len(uploaded_files) >= 2:
            _render_comparison(
                [f.name for f in uploaded_files],
                st.session_state.analysis_results,
                analyzer,
            )
        else:
            # Show tabs for each analysed contract
            filenames = list(st.session_state.analysis_results.keys())
            if len(filenames) > 1:
                contract_tabs = st.tabs([f"📄 {fn[:30]}" for fn in filenames])
                for tab, fn in zip(contract_tabs, filenames):
                    with tab:
                        _render_analysis(
                            st.session_state.analysis_results[fn],
                            fn,
                            analyzer,
                            vector_store,
                        )
            else:
                _render_analysis(
                    st.session_state.analysis_results[filenames[0]],
                    filenames[0],
                    analyzer,
                    vector_store,
                )
    elif not st.session_state.analysis_complete:
        _render_hero()


if __name__ == "__main__":
    main()
