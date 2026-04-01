# DECISIONS.md — Technical Architecture Decisions for ContractIQ

---

## 1. Why Groq (llama-3.3-70b-versatile) Instead of OpenAI GPT

**Decision**: Replace OpenAI GPT-4o-mini with Groq's `llama-3.3-70b-versatile`.

**Reasons**:
- **Speed**: Groq's LPU hardware delivers ~450-500 tokens/second vs OpenAI's ~60-80 — critical for large contracts with many LLM calls
- **Cost**: Groq offers very competitive pricing with a generous free tier
- **Quality**: Llama 3.3 70B matches GPT-4-class performance on instruction-following and structured JSON tasks
- **OpenAI-compatible API**: Minimal code changes — same chat completions structure
- **Production stability**: Listed as a Groq production model (not preview) — guaranteed API stability

**Trade-offs**: Llama 3.3 70B may occasionally produce less precise legal citations vs GPT-4o, but its performance on structured JSON extraction is excellent when prompted correctly.

---

## 2. Why Local Embeddings (sentence-transformers) Instead of OpenAI Embeddings

**Decision**: Use `all-MiniLM-L6-v2` from HuggingFace sentence-transformers instead of OpenAI's `text-embedding-3-small`.

**Reasons**:
- **No API cost**: Embeddings are compute-intensive; using an API for every chunk of every contract would be expensive
- **Speed**: Local CPU inference is fast enough for document-scale embedding (<1s per section)
- **Privacy**: Contract text never leaves the machine for embedding computation
- **Quality**: `all-MiniLM-L6-v2` is a proven, high-quality model for legal text retrieval tasks
- **Offline capable**: Works without internet after the initial model download (~90MB)

**Trade-offs**: Slightly lower embedding quality than OpenAI's models, but acceptable for clause-level semantic search.

---

## 3. Why ChromaDB Over FAISS

**Decision**: Use ChromaDB with persistent storage over FAISS (pure in-memory).

**Reasons**:
- **Persistence**: ChromaDB stores collections on disk — contract indexes survive application restarts
- **Metadata filtering**: ChromaDB supports filtering by metadata fields (section_type, clause_type) — enables targeted retrieval like "find only TERMINATION clauses"
- **Multi-collection support**: Each uploaded contract gets its own named collection, cleanly isolated
- **Easy management**: `list_collections()`, `delete_collection()` APIs simplify session management
- **No serialization overhead**: No need to save/load FAISS indices manually

**Trade-offs**: ChromaDB is slightly slower than FAISS for pure ANN search, but the metadata filtering and persistence benefits outweigh this for a document-analysis use case.

---

## 4. Why PyMuPDF Over PyPDF2

**Decision**: Use PyMuPDF (`fitz`) for PDF text extraction.

**Reasons**:
- **Better text quality**: PyMuPDF preserves text layout and structure far better than PyPDF2 on complex legal documents
- **Table detection**: `page.find_tables()` can detect tabular content (important for payment schedules)
- **Image detection**: `page.get_images()` identifies scanned pages so we can warn users
- **Encryption detection**: `doc.is_encrypted` provides clean detection of password-protected PDFs
- **Performance**: Significantly faster than PyPDF2 for multi-page documents
- **Active maintenance**: PyMuPDF is actively maintained; PyPDF2 has been superseded by pypdf

**Trade-offs**: PyMuPDF is a binary extension (~10MB) vs PyPDF2's pure Python, but the extraction quality difference is substantial for legal texts.

---

## 5. Why Section-Based Chunking Over Fixed-Size Chunking

**Decision**: Primary strategy is legal structure-aware section detection, with fixed-size (`RecursiveCharacterTextSplitter`) as fallback.

**Reasons**:
- **Legal clause integrity**: A confidentiality clause must be analysed as a whole unit — splitting mid-clause destroys semantic meaning
- **Better classification**: LLM clause classification works far better on complete sections than arbitrary 1500-char chunks
- **Accurate risk detection**: Risk patterns (e.g., uncapped liability) are clause-level concepts that span multiple sentences
- **Fallback safety**: Many contracts lack consistent structural markers; the RecursiveCharacterTextSplitter fallback ensures all documents can be processed

**Trade-offs**: Pattern-based splitting can miss sections in poorly structured documents, which is why the fallback is essential.

---

## 6. Why fpdf2 for Report Generation

**Decision**: Use fpdf2 instead of ReportLab or WeasyPrint.

**Reasons**:
- **Lightweight**: No complex C dependencies, no Cairo, no Pango — installs cleanly on all platforms
- **Simple API**: Straightforward imperative drawing API well-suited for fixed-layout business reports
- **Streamlit-compatible**: Returns bytes directly via `pdf.output()` — trivial to integrate with `st.download_button`
- **No license complexity**: fpdf2 is MIT licensed; ReportLab's open-source version has restrictions

**Trade-offs**: Lower-level API than ReportLab means more manual layout work. HTML-to-PDF is not supported, but our custom multi-page layout doesn't need it.

---

## 7. Why Pure LangChain Instead of Hybrid LangChain + LlamaIndex

**Decision**: Use LangChain + Groq SDK directly instead of the planned hybrid LangChain + LlamaIndex approach.

**Reasons**:
- **Compatibility**: LlamaIndex's integration with Groq models requires additional adapters that may conflict with ChromaDB versions
- **Simplicity**: Direct Groq SDK calls give us full control over prompts, JSON parsing, and error handling without framework abstractions
- **Fewer dependencies**: Removing LlamaIndex reduces dependency footprint by ~15 packages
- **Sufficient for use case**: LangChain's Document schema and ChromaDB integration cover all required functionality without LlamaIndex's additional indexing abstractions

---

## 8. Indian Legal Compliance Considerations

ContractIQ's risk analysis is tuned for:

- **Indian Contract Act, 1872**: Non-competes are largely unenforceable under Section 27; the system flags overly broad non-compete clauses
- **IT Act, 2000**: Data-handling clauses not mentioning legal obligations under the DPDP Act are flagged
- **GST Act**: Payment clauses that don't mention GST applicability are flagged as potential compliance risks
- **Labour Laws**: Employment contract analysis checks for PF, ESI, and minimum wage compliance references
- **Arbitration & Conciliation Act, 1996**: Dispute resolution clauses are checked for Arbitration Act alignment

**Limitation**: The system is not a substitute for a legal professional and cannot account for state-specific laws, recent judicial interpretations, or custom contractual arrangements.

---

## 9. Known Limitations

| Limitation | Workaround |
|---|---|
| No OCR support | Users must upload text-selectable PDFs |
| English only | Hindi/regional language contracts may produce poor results |
| Max ~50 pages effectively | Very large contracts are truncated in LLM calls |
| No real-time law database | Indian law references are based on training data, not live databases |
| AI hallucination risk | All outputs should be verified by a qualified legal professional |
| Scanned PDFs unsupported | Page-level warning shown; user advised to use OCR tool first |

---

## 10. Security Considerations

- API key stored in `.env` (never committed to version control via `.gitignore`)
- ChromaDB data stored locally — no cloud sync by default
- Contract text is sent to Groq API for LLM inference; users should review Groq's data usage policies for sensitive documents
- No authentication layer — intended for local/internal use; add Streamlit auth for production deployment
