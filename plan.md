⚖️ PROJECT 2: Legal Contract Analyzer — "ContractIQ"
markdown
# BUILD REQUEST: RAG-Based Legal Contract Analyzer — "ContractIQ"

## ROLE
You are a senior AI engineer specializing in legal-tech AI systems. Build
the COMPLETE project from scratch — every file, every function, fully working.
This is a domain-specific RAG application for the Indian legal and business context.

## PROJECT OVERVIEW
Build a Streamlit application called "ContractIQ" that allows users to:
1. Upload legal contracts/agreements (PDF format — NDAs, employment agreements,
 service agreements, rental agreements, vendor contracts)
2. Automatically extract and classify key clauses (termination, indemnity,
 liability, confidentiality, payment terms, dispute resolution, etc.)
3. Flag potential risks with severity ratings
4. Ask natural language questions about any clause or section
5. Generate a structured Contract Summary Report (downloadable as PDF)
6. Compare two contracts side-by-side highlighting differences

## TECH STACK (MANDATORY)
- **Frontend**: Streamlit (latest)
- **LLM**: OpenAI GPT-4o-mini (via langchain-openai)
- **Embeddings**: OpenAI text-embedding-3-small
- **Vector Store**: ChromaDB (persistent storage)
- **Orchestration**: LangChain + LlamaIndex (hybrid — LangChain for chains,
LlamaIndex for document indexing)
- **PDF Processing**: PyMuPDF (fitz) for high-quality extraction
- **Report Generation**: fpdf2 for PDF report generation
- **Environment**: python-dotenv

## DETAILED ARCHITECTURE

### 1. Document Processor (`src/document_processor.py`)

```python
class LegalDocumentProcessor:
  def __init__(self):
      """Initialize PDF processor with legal-specific configurations."""

  def extract_text_from_pdf(self, uploaded_file) -> dict:
      """
      Extract text from PDF using PyMuPDF (fitz).
      Returns: {
          "full_text": str,
          "pages": [
              {
                  "page_number": int,
                  "text": str,
                  "has_tables": bool,
                  "has_images": bool
              }
          ],
          "metadata": {
              "filename": str,
              "total_pages": int,
              "file_size_kb": float,
              "extraction_timestamp": str
          }
      }
      Handle: encrypted PDFs (warn user), scanned PDFs (warn — no OCR),
      empty pages.
      """

  def split_into_sections(self, full_text: str) -> List[dict]:
      """
      Intelligently split legal document into sections/clauses.
      Use pattern recognition to detect:
      - Numbered sections (1., 1.1, 1.1.1, Article I, Section 1)
      - Named clauses (CONFIDENTIALITY, TERMINATION, INDEMNIFICATION, etc.)
      - Preamble / Recitals / Whereas clauses
      - Schedules / Annexures / Exhibits

      Returns list of: {
          "section_id": str,
          "section_title": str,
          "section_text": str,
          "section_type": str (preamble/clause/schedule/definition),
          "page_numbers": List[int],
          "word_count": int
      }

      If no clear structure detected, fall back to
      RecursiveCharacterTextSplitter with:
      - chunk_size=1500, overlap=300
      - Legal-specific separators:
        ["\n\nArticle", "\n\nSection", "\n\nClause", "\n\n",
         "\n", ". ", " "]
      """

  def create_langchain_documents(self,
      sections: List[dict]) -> List[Document]:
      """
      Convert sections to LangChain Document objects with rich metadata:
      - source, section_id, section_title, section_type, page_numbers
      """

2. Vector Store Manager (src/vector_store.py)
python
class LegalVectorStore:
  def __init__(self, persist_directory: str = "./chroma_legal_db"):
      """
      Initialize ChromaDB with persistent storage.
      Use OpenAI text-embedding-3-small for embeddings.
      """

  def create_index(self, documents: List[Document],
      collection_name: str) -> None:
      """
      Create a new ChromaDB collection for the uploaded document.
      Collection name = sanitized filename + timestamp.
      Include all metadata in the storage.
      """

  def query(self, collection_name: str, query: str,
      k: int = 5, filter_dict: dict = None) -> List[Document]:
      """
      Query the vector store with optional metadata filtering.
      filter_dict can filter by section_type, page_numbers, etc.
      Return top-k relevant chunks with metadata.
      """

  def get_all_collections(self) -> List[str]:
      """List all stored document collections."""

  def delete_collection(self, collection_name: str) -> None:
      """Delete a specific collection."""

3. Contract Analyzer Engine (src/contract_analyzer.py)

This is the core intelligence layer. Each function uses GPT-4o-mini with specialized legal prompts.

python
class ContractAnalyzer:
  def __init__(self, llm=None):
      """Initialize with GPT-4o-mini, temperature=0."""

  def extract_key_metadata(self, full_text: str) -> dict:
      """
      Extract from the contract:
      {
          "contract_type": str (NDA/Employment/Service/Rental/Vendor/Other),
          "parties": [
              {"name": str, "role": str (Party A/Party B/Employer/etc.),
               "description": str}
          ],
          "effective_date": str or null,
          "expiry_date": str or null,
          "governing_law": str (e.g., "Laws of India", "State of Maharashtra"),
          "jurisdiction": str,
          "contract_value": str or null,
          "currency": str or null,
          "renewal_terms": str or null,
          "execution_status": str (draft/executed/unsigned)
      }
      Use JSON mode for structured output.
      """

  def classify_clauses(self,
      sections: List[dict]) -> List[dict]:
      """
      For each section, classify into one of these clause types:
      - DEFINITIONS
      - SCOPE_OF_WORK
      - PAYMENT_TERMS
      - CONFIDENTIALITY
      - INTELLECTUAL_PROPERTY
      - TERMINATION
      - INDEMNIFICATION
      - LIABILITY_LIMITATION
      - NON_COMPETE
      - NON_SOLICITATION
      - DISPUTE_RESOLUTION
      - FORCE_MAJEURE
      - GOVERNING_LAW
      - REPRESENTATIONS_WARRANTIES
      - DATA_PROTECTION
      - INSURANCE
      - AMENDMENT
      - ASSIGNMENT
      - NOTICES
      - GENERAL_PROVISIONS
      - OTHER

      Return enriched sections with added 'clause_type' field.
      Process in batches of 5 sections per LLM call for efficiency.
      """

  def analyze_risks(self,
      classified_sections: List[dict]) -> List[dict]:
      """
      For each classified section, identify risks.
      Risk analysis should check for:

      1. MISSING CLAUSES: Check if critical clauses are absent
         (e.g., no termination clause, no liability cap, no data
         protection clause — especially important for Indian IT contracts)

      2. ONE-SIDED TERMS: Identify clauses heavily favoring one party
         (e.g., unlimited liability for one side, one-sided termination)

      3. VAGUE LANGUAGE: Flag undefined terms, ambiguous obligations
         ("reasonable efforts", "as soon as practicable" without timeline)

      4. COMPLIANCE RISKS: Flag potential issues with:
         - Indian Contract Act, 1872 (unreasonable non-competes,
           consideration issues)
         - IT Act, 2000 (data protection obligations)
         - GST implications (missing GST clauses in payment terms)
         - Labour law compliance (for employment contracts)

      5. FINANCIAL RISKS: Uncapped penalties, unreasonable payment terms,
         hidden costs, auto-renewal without notice

      6. TERMINATION RISKS: No exit clause, unreasonable notice period,
         unclear post-termination obligations

      Return list of: {
          "risk_id": str,
          "section_reference": str,
          "risk_type": str,
          "severity": "🔴 HIGH" | "🟡 MEDIUM" | "🟢 LOW",
          "description": str,
          "specific_text": str (the problematic text excerpt),
          "recommendation": str (suggested fix/negotiation point),
          "legal_reference": str (relevant Indian law reference, if any)
      }
      """

  def generate_summary_report(self, metadata: dict,
      classified_sections: List[dict],
      risks: List[dict]) -> dict:
      """
      Generate a comprehensive contract summary:
      {
          "executive_summary": str (3-5 sentences overview),
          "contract_metadata": dict (from extract_key_metadata),
          "key_terms": [
              {"term": str, "details": str, "section_ref": str}
          ],
          "obligations_party_a": [str],
          "obligations_party_b": [str],
          "key_dates_deadlines": [
              {"date": str, "event": str, "section_ref": str}
          ],
          "financial_summary": {
              "total_value": str,
              "payment_schedule": str,
              "penalties": str
          },
          "risk_summary": {
              "total_risks": int,
              "high_risks": int,
              "medium_risks": int,
              "low_risks": int,
              "top_3_risks": [str]
          },
          "negotiation_points": [str] (top 5 suggested negotiation items),
          "overall_risk_score": float (1-10, where 10 = very risky)
      }
      """

  def compare_contracts(self, doc1_sections: List[dict],
      doc2_sections: List[dict],
      doc1_name: str, doc2_name: str) -> dict:
      """
      Compare two contracts and identify:
      {
          "common_clauses": [{"clause_type": str,
            "doc1_summary": str, "doc2_summary": str}],
          "only_in_doc1": [{"clause_type": str, "summary": str}],
          "only_in_doc2": [{"clause_type": str, "summary": str}],
          "key_differences": [
              {
                  "clause_type": str,
                  "aspect": str,
                  "doc1_position": str,
                  "doc2_position": str,
                  "which_is_better": str,
                  "recommendation": str
              }
          ],
          "overall_comparison": str (paragraph summary)
      }
      """

  def answer_question(self, question: str,
      relevant_chunks: List[Document],
      contract_metadata: dict) -> dict:
      """
      Answer a natural language question about the contract.
      Use a legal-expert system prompt.
      Return: {
          "answer": str,
          "confidence": "HIGH" | "MEDIUM" | "LOW",
          "source_sections": [str] (section references),
          "relevant_quotes": [str] (direct quotes from contract),
          "legal_note": str (any important legal caveat/disclaimer)
      }
      Always include disclaimer: "This is AI-generated analysis and
      should not be considered legal advice. Please consult a
      qualified legal professional."
      """

4. PDF Report Generator (src/report_generator.py)
python
class ContractReportGenerator:
  def __init__(self):
      """Initialize FPDF2 with professional formatting."""

  def generate_pdf_report(self, summary: dict, risks: List[dict],
      metadata: dict, output_path: str = None) -> bytes:
      """
      Generate a professional PDF report with:

      Page 1: Cover Page
      - Title: "Contract Analysis Report"
      - ContractIQ logo/branding (text-based)
      - Contract name, parties, date of analysis
      - Disclaimer at bottom

      Page 2: Executive Summary
      - Overall risk score (visual gauge)
      - Key findings (bullet points)
      - Contract metadata table

      Page 3: Clause Analysis
      - Table of all identified clauses with:
        clause_type | section_ref | status (✅ Present | ⚠️ Flagged | ❌ Missing)

      Page 4-5: Risk Assessment
      - Risk summary statistics
      - Detailed risk table:
        Risk | Severity | Section | Description | Recommendation

      Page 6: Obligations Summary
      - Party A obligations (numbered list)
      - Party B obligations (numbered list)

      Page 7: Financial Summary
      - Payment terms, value, penalties, key dates

      Page 8: Recommendations
      - Top negotiation points
      - Suggested amendments
      - Next steps

      Last Page: Disclaimer
      - Full legal disclaimer about AI-generated analysis

      Styling:
      - Professional fonts (Helvetica)
      - Color-coded severity (red/yellow/green)
      - Consistent margins, headers, footers
      - Page numbers
      - Table of contents on page 2

      Return PDF as bytes for Streamlit download.
      """

5. Streamlit Application (app.py)

Page Config:

Title: "⚖️ ContractIQ — AI Legal Contract Analyzer"
Layout: wide
Icon: ⚖️

Sidebar:

Logo/Title: "⚖️ ContractIQ"
Upload Section:
st.file_uploader for PDF (accept_multiple_files=True, max 2 files)
"📋 Analyze Contract" button (primary)
"🔄 Compare Contracts" button (shown only when 2 files uploaded)
"🗑️ Clear Analysis" button
Analysis Options:
Checkbox: Include risk analysis (default: True)
Checkbox: Generate downloadable report (default: True)
Checkbox: Indian law compliance check (default: True)
Select: Contract type hint (Auto-detect, NDA, Employment, Service, Rental, Vendor, Other)
Chat Section:
"💬 Ask about the contract" — text input
Show mini chat history in sidebar
Footer:
"⚠️ AI analysis — not legal advice"
"Built with LangChain + ChromaDB"

Main Area — Before Upload:

Hero section:
Title: "⚖️ ContractIQ"
Subtitle: "AI-Powered Legal Contract Analysis"
4 feature cards in columns:
📋 Clause Extraction
🚨 Risk Detection
💬 Contract Q&A
📊 Compare Contracts
Sample use cases list
Disclaimer banner at bottom

Main Area — During Analysis:

Multi-step progress indicator:
Step 1: 📄 Extracting document text... ✅
Step 2: 🔍 Identifying clauses... ✅
Step 3: ⚖️ Classifying clause types... (spinner)
Step 4: 🚨 Analyzing risks...
Step 5: 📝 Generating summary...
Step 6: 📊 Building report...
Estimated time: "~30-60 seconds per contract"

Main Area — After Analysis (Single Contract):

Row 1: Contract Overview (full width)

Contract type badge (e.g., 🏢 Service Agreement)

Parties (with roles)

Key dates

Overall Risk Score — large visual meter/gauge (1-3 🟢, 4-6 🟡, 7-10 🔴)

Row 2: Risk Summary (3 columns)

🔴 High Risks count (large number)

🟡 Medium Risks count

🟢 Low Risks count

Row 3: Clause Map (full width)

Visual grid/table showing ALL expected clause types

Each cell shows:

✅ Present (green) — clause found and healthy
⚠️ Flagged (yellow) — clause found but has risks
❌ Missing (red) — clause not found in contract

Clicking a clause type expands to show the actual text

Row 4: Detailed Analysis (tabbed view — st.tabs)

Tab 1: 📋 All Clauses

Expandable sections for each identified clause
Each shows: clause type badge, full text, page reference

Tab 2: 🚨 Risk Analysis

Risk cards sorted by severity
Each card: severity badge, risk type, description, problematic text (highlighted), recommendation, legal reference

Tab 3: 📝 Executive Summary

Full generated summary in clean markdown

Tab 4: 💰 Financial Terms

Payment terms, contract value, penalties, deadlines

Tab 5: ✅ Obligations

Two-column layout: Party A obligations | Party B obligations

Tab 6: 🎯 Negotiation Points

Top recommended negotiation items with rationale

Row 5: Contract Q&A Chat (full width)

Chat interface using st.chat_message()

User can ask any question about the contract

Responses include citations and confidence level

Disclaimer shown below each answer

Row 6: Download Section

"📥 Download Full Report (PDF)" — download button

"📥 Download Risk Summary (CSV)" — download button

"📥 Download Raw Analysis (JSON)" — download button

Main Area — Compare Mode (Two Contracts):

Side-by-side layout
Left column: Contract 1 summary
Right column: Contract 2 summary
Center: Differences highlighted
Bottom: Comparison table showing clause-by-clause differences
Download comparison report
6. Session State Management
python
# Required session state variables:
st.session_state.documents = {}        # {filename: processed_data}
st.session_state.current_analysis = {} # current contract analysis results
st.session_state.chat_history = []     # Q&A chat messages
st.session_state.vector_stores = {}    # {filename: collection_name}
st.session_state.analysis_complete = False
st.session_state.comparison_mode = False

7. Configuration Files
requirements.txt
streamlit>=1.30.0
langchain>=0.1.0
langchain-openai>=0.0.5
langchain-community>=0.0.10
llama-index>=0.10.0
chromadb>=0.4.22
PyMuPDF>=1.23.0
fpdf2>=2.7.0
openai>=1.10.0
tiktoken>=0.5.0
python-dotenv>=1.0.0
pandas>=2.1.0

.env.example
OPENAI_API_KEY=your-api-key-here
CHROMA_PERSIST_DIR=./chroma_legal_db

DECISIONS.md

Write detailed technical decisions:

Why ChromaDB over FAISS (persistence, metadata filtering for clause types)
Why PyMuPDF over PyPDF2 (better text extraction, table detection, images)
Why GPT-4o-mini over GPT-4o (cost — legal analysis may need many calls)
Why section-based chunking over fixed-size (preserves legal clause integrity)
Why fpdf2 for reports (lightweight, no heavy dependencies like ReportLab)
Indian legal compliance considerations and limitations
Why hybrid LangChain + LlamaIndex approach
Known limitations (no OCR for scanned docs, English only, etc.)
README.md

Comprehensive README with:

Title with emoji, description
Demo GIF placeholder
Features list with Indian legal context
Architecture diagram (ASCII): PDF → PyMuPDF → Section Splitter → ChromaDB → LLM Analysis → Report
Prerequisites
Installation steps
Usage guide
Supported contract types
Indian law references covered
Limitations and disclaimers
Project structure
License: MIT
FILE STRUCTURE
contract-iq/
├── app.py
├── src/
│   ├── __init__.py
│   ├── document_processor.py
│   ├── vector_store.py
│   ├── contract_analyzer.py
│   └── report_generator.py
├── requirements.txt
├── .env.example
├── .gitignore
├── DECISIONS.md
├── README.md
└── LICENSE

IMPORTANT REQUIREMENTS
ALL code must have type hints and docstrings
Error handling with user-friendly messages
EVERY LLM call must use JSON mode for structured outputs
Legal disclaimer must appear on EVERY page of the app
No placeholder code — complete and working
Cache expensive operations (embeddings, LLM calls for same document)
Handle contracts up to 50 pages
Total cost per analysis should be tracked and displayed
OUTPUT

Provide COMPLETE code for EVERY file. Do not skip, summarize, or truncate anything. Write every single line of code.


---
