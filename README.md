# ⚖️ ContractIQ — AI-Powered Legal Contract Analyzer

> **Intelligent contract analysis for Indian businesses, powered by Groq AI**

ContractIQ is a production-ready Streamlit application that leverages large language models to automatically extract, classify, and risk-assess legal contracts — with context-aware Indian law compliance checks.

---

## 🌟 Features

| Feature | Description |
|---|---|
| 📋 **Clause Extraction** | Automatically detects 20+ standard legal clause types |
| 🚨 **Risk Detection** | Flags HIGH / MEDIUM / LOW risks with Indian law references |
| 💬 **Contract Q&A** | Natural language Q&A with source citations and confidence scores |
| 📊 **Contract Comparison** | Side-by-side comparison of two contracts |
| 📥 **Report Export** | Downloadable PDF, CSV (risks), and JSON (raw analysis) |
| 🇮🇳 **Indian Law Focus** | Checks Indian Contract Act, IT Act, GST, Labour law compliance |

---

## 🏗️ Architecture

```
PDF Upload
    │
    ▼
PyMuPDF (fitz) ─── Text Extraction ──► Page-level data
    │
    ▼
Section Splitter ─── Pattern detection → Legal clause sections
    │
    ▼
ChromaDB ◄── HuggingFace Embeddings (all-MiniLM-L6-v2, local, free)
    │
    ├──► Semantic Search (for Q&A)
    │
    ▼
Groq LLM (llama-3.3-70b-versatile)
    │
    ├──► Metadata Extraction  (contract type, parties, dates)
    ├──► Clause Classification (20+ types)
    ├──► Risk Analysis         (6 risk categories + Indian law)
    ├──► Summary Generation    (executive summary, obligations, financials)
    ├──► Q&A Engine            (cited answers with confidence)
    └──► Contract Comparison   (clause-by-clause diff)
    │
    ▼
fpdf2 ──► Professional PDF Report (9 pages)
    │
    ▼
Streamlit UI ──► Interactive results, downloads, chat
```

---

## 📦 Prerequisites

- Python 3.10+
- Groq API Key (free at [console.groq.com](https://console.groq.com))
- ~500 MB disk space (for sentence-transformers model download on first run)

---

## 🚀 Installation

```bash
# 1. Clone / navigate to project
cd ContractIQ

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
copy .env.example .env
# Edit .env and add your GROQ_API_KEY

# 5. Run the application
streamlit run app.py
```

---

## 🔑 Configuration

Edit `.env`:

```env
GROQ_API_KEY=gsk_your_key_here
CHROMA_PERSIST_DIR=./chroma_legal_db
```

---

## 💻 Usage

### Single Contract Analysis
1. Upload a PDF in the sidebar
2. Configure analysis options
3. Click **📋 Analyze Contract**
4. Review results across 6 analysis tabs
5. Download reports (PDF / CSV / JSON)

### Contract Q&A
- Type any question in the chat input at the bottom
- Or use the sidebar quick-ask
- Responses include source citations and confidence scoring

### Contract Comparison
1. Upload **2 PDFs** in the sidebar
2. Click **🔄 Compare Contracts**
3. Review clause-by-clause differences

---

## 📂 Supported Contract Types

- Non-Disclosure Agreements (NDAs)
- Employment Agreements
- Service / Consulting Agreements
- Rental / Lease Agreements
- Vendor / Supply Contracts
- Partnership Agreements
- Any standard legal contract in English

---

## 🇮🇳 Indian Law References

ContractIQ checks compliance against:

| Law | Scope |
|---|---|
| Indian Contract Act, 1872 | Non-competes, consideration, enforceability |
| IT Act, 2000 | Data protection, electronic records |
| GST Act | Missing GST clauses in payment terms |
| Payment of Wages Act | Payment timelines in employment contracts |
| Arbitration & Conciliation Act, 1996 | Dispute resolution clauses |
| Limitation Act, 1963 | Limitation periods |

---

## 📁 Project Structure

```
ContractIQ/
├── app.py                   # Main Streamlit application
├── src/
│   ├── __init__.py
│   ├── document_processor.py  # PDF extraction + section splitting
│   ├── vector_store.py        # ChromaDB + HuggingFace embeddings
│   ├── contract_analyzer.py   # Groq LLM analysis engine
│   └── report_generator.py    # fpdf2 PDF report generator
├── requirements.txt
├── .env.example
├── .env                     # (not committed — your API keys)
├── .gitignore
├── DECISIONS.md             # Technical architecture decisions
└── README.md
```

---

## ⚠️ Limitations

- **No OCR**: Scanned/image-only PDFs cannot be processed (text must be selectable)
- **English only**: Optimised for English-language contracts; Hindi/regional language contracts may produce inaccurate results
- **Not legal advice**: AI analysis requires human legal expert review
- **Context window**: Very large contracts (50+ pages) may be truncated for LLM calls
- **Indian law focus**: International jurisdiction references may be less detailed

---

## 🔒 Data Privacy

- Uploaded PDFs are processed in memory only
- Vector embeddings stored locally in `chroma_legal_db/`
- No data is sent to third parties except the contract text sent to Groq API for LLM analysis
- Review [Groq's privacy policy](https://groq.com/privacy-policy/) before uploading sensitive documents

---

## 📄 License

MIT License — See [LICENSE](./LICENSE) for details.

---

## 🙏 Tech Stack

- **LLM**: [Groq](https://groq.com) — `llama-3.3-70b-versatile`
- **Embeddings**: [SentenceTransformers](https://www.sbert.net/) — `all-MiniLM-L6-v2`
- **Vector DB**: [ChromaDB](https://www.trychroma.com/)
- **Orchestration**: [LangChain](https://langchain.com/)
- **PDF Extraction**: [PyMuPDF](https://pymupdf.readthedocs.io/)
- **PDF Reports**: [fpdf2](https://py-pdf.github.io/fpdf2/)
- **UI**: [Streamlit](https://streamlit.io/)

---

> ⚖️ *ContractIQ is an AI tool, not a law firm. Always consult a qualified legal professional for specific legal advice.*
