"""
Contract Analyzer Engine for ContractIQ
Core intelligence layer — all LLM calls route through Groq (llama-3.3-70b-versatile).
"""

import json
import logging
import re
from typing import Any, Dict, List, Optional

from groq import Groq
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

# Best Groq production model as of 2025
GROQ_MODEL = "llama-3.3-70b-versatile"

# Clause type taxonomy
CLAUSE_TYPES = [
    "DEFINITIONS",
    "SCOPE_OF_WORK",
    "PAYMENT_TERMS",
    "CONFIDENTIALITY",
    "INTELLECTUAL_PROPERTY",
    "TERMINATION",
    "INDEMNIFICATION",
    "LIABILITY_LIMITATION",
    "NON_COMPETE",
    "NON_SOLICITATION",
    "DISPUTE_RESOLUTION",
    "FORCE_MAJEURE",
    "GOVERNING_LAW",
    "REPRESENTATIONS_WARRANTIES",
    "DATA_PROTECTION",
    "INSURANCE",
    "AMENDMENT",
    "ASSIGNMENT",
    "NOTICES",
    "GENERAL_PROVISIONS",
    "OTHER",
]


def _parse_json_response(raw: str) -> Any:
    """
    Robustly extract JSON from LLM output that may contain markdown fences.
    """
    # Strip markdown code fences if present
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\n?", "", raw)
        raw = re.sub(r"\n?```$", "", raw.strip())

    # Find the first { or [ to handle any leading prose
    for start_char, end_char in [("{", "}"), ("[", "]")]:
        idx = raw.find(start_char)
        if idx != -1:
            # Find matching closing bracket
            candidate = raw[idx:]
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass

    # Last resort — try as-is
    return json.loads(raw)


class ContractAnalyzer:
    """
    Core AI analysis engine for legal contracts.
    Uses Groq (llama-3.3-70b-versatile) exclusively — no OpenAI dependency.
    """

    def __init__(self, groq_api_key: str) -> None:
        """
        Initialise the analyzer with Groq LLM.

        Args:
            groq_api_key: Groq API key.
        """
        self.client = Groq(api_key=groq_api_key)
        self.model = GROQ_MODEL
        logger.info("ContractAnalyzer initialised with model '%s'.", self.model)

    # ------------------------------------------------------------------
    # Internal LLM call helper
    # ------------------------------------------------------------------

    def _llm_call(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> str:
        """
        Make a single LLM call to Groq and return the text content.

        Args:
            system_prompt: System message for context.
            user_prompt: User message with the actual task.
            temperature: Sampling temperature (0 for deterministic).
            max_tokens: Maximum tokens in response.

        Returns:
            Raw text content from the model.
        """
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content or ""

    def _llm_json_call(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> Any:
        """
        Make an LLM call that expects a JSON response.
        Automatically appends JSON formatting instructions to the prompts.
        """
        json_system = (
            system_prompt
            + "\n\nIMPORTANT: You MUST respond with valid JSON only. "
            "Do NOT include any explanation, markdown fences, or prose outside the JSON."
        )
        raw = self._llm_call(json_system, user_prompt, temperature, max_tokens)
        try:
            return _parse_json_response(raw)
        except (json.JSONDecodeError, ValueError) as exc:
            logger.error("JSON parse error: %s\nRaw response: %s", exc, raw[:500])
            raise ValueError(f"LLM returned invalid JSON: {exc}") from exc

    # ------------------------------------------------------------------
    # 1. Extract key metadata
    # ------------------------------------------------------------------

    def extract_key_metadata(self, full_text: str) -> Dict[str, Any]:
        """
        Extract structured contract metadata from the full document text.

        Args:
            full_text: Complete contract text (first 6000 chars for efficiency).

        Returns:
            dict with contract_type, parties, dates, governing_law, etc.
        """
        excerpt = full_text[:6000]

        system_prompt = (
            "You are an expert Indian legal analyst specialising in contract review. "
            "Analyse the provided contract text and extract structured metadata."
        )

        user_prompt = f"""Analyse this contract excerpt and return a JSON object with exactly these fields:

{{
  "contract_type": "<NDA|Employment|Service|Rental|Vendor|Other>",
  "parties": [
    {{"name": "<party name>", "role": "<Party A|Party B|Employer|Employee|Service Provider|Client|Landlord|Tenant|etc>", "description": "<brief description>"}}
  ],
  "effective_date": "<date string or null>",
  "expiry_date": "<date string or null>",
  "governing_law": "<e.g. Laws of India, State of Maharashtra>",
  "jurisdiction": "<city/court description>",
  "contract_value": "<monetary value or null>",
  "currency": "<INR|USD|EUR|null>",
  "renewal_terms": "<auto-renewal description or null>",
  "execution_status": "<draft|executed|unsigned>"
}}

CONTRACT TEXT:
{excerpt}"""

        try:
            result = self._llm_json_call(system_prompt, user_prompt)
            # Ensure it's a dict
            if not isinstance(result, dict):
                result = {}
        except Exception as exc:
            logger.error("extract_key_metadata failed: %s", exc)
            result = {
                "contract_type": "Unknown",
                "parties": [],
                "effective_date": None,
                "expiry_date": None,
                "governing_law": "Not specified",
                "jurisdiction": "Not specified",
                "contract_value": None,
                "currency": None,
                "renewal_terms": None,
                "execution_status": "unknown",
            }
        return result

    # ------------------------------------------------------------------
    # 2. Classify clauses
    # ------------------------------------------------------------------

    def classify_clauses(self, sections: List[Dict]) -> List[Dict]:
        """
        Classify each section into one of the predefined clause types.
        Processes in batches of 5 sections per LLM call.

        Args:
            sections: List of section dicts (from document_processor).

        Returns:
            Same list with an additional 'clause_type' key on each item.
        """
        BATCH_SIZE = 5
        enriched: List[Dict] = []
        clause_types_str = ", ".join(CLAUSE_TYPES)

        system_prompt = (
            "You are an expert legal analyst. Classify each legal document section "
            "into the most appropriate clause type from the allowed list."
        )

        for batch_start in range(0, len(sections), BATCH_SIZE):
            batch = sections[batch_start: batch_start + BATCH_SIZE]

            sections_json = []
            for s in batch:
                sections_json.append({
                    "section_id": s["section_id"],
                    "section_title": s["section_title"],
                    "section_text": s["section_text"][:600],  # Truncate for cost
                })

            user_prompt = f"""Classify each of the following legal document sections.

Allowed clause types: {clause_types_str}

Sections:
{json.dumps(sections_json, indent=2)}

Return a JSON array where each element has:
{{"section_id": "<id>", "clause_type": "<one of the allowed types>"}}"""

            try:
                classifications = self._llm_json_call(system_prompt, user_prompt, max_tokens=1000)
                # Build lookup
                lookup: Dict[str, str] = {}
                if isinstance(classifications, list):
                    for item in classifications:
                        if isinstance(item, dict) and "section_id" in item:
                            lookup[item["section_id"]] = item.get("clause_type", "OTHER")
            except Exception as exc:
                logger.error("classify_clauses batch failed: %s", exc)
                lookup = {}

            for sec in batch:
                sec_copy = dict(sec)
                sec_copy["clause_type"] = lookup.get(sec["section_id"], "OTHER")
                enriched.append(sec_copy)

        return enriched

    # ------------------------------------------------------------------
    # 3. Risk analysis
    # ------------------------------------------------------------------

    def analyze_risks(self, classified_sections: List[Dict]) -> List[Dict]:
        """
        Identify legal risks across the classified contract sections.

        Args:
            classified_sections: Output from classify_clauses().

        Returns:
            List of risk dicts with severity, description, recommendation, etc.
        """
        risks: List[Dict] = []

        # Check for missing critical clauses first
        found_types = {s.get("clause_type", "OTHER") for s in classified_sections}
        critical_clauses = [
            "TERMINATION", "INDEMNIFICATION", "LIABILITY_LIMITATION",
            "CONFIDENTIALITY", "DISPUTE_RESOLUTION", "GOVERNING_LAW",
        ]
        for clause_type in critical_clauses:
            if clause_type not in found_types:
                risks.append({
                    "risk_id": f"RISK_MISSING_{clause_type}",
                    "section_reference": "N/A — Not Found",
                    "risk_type": "MISSING_CLAUSE",
                    "severity": "🔴 HIGH",
                    "description": (
                        f"Critical clause '{clause_type.replace('_', ' ')}' is absent from the contract."
                    ),
                    "specific_text": "",
                    "recommendation": (
                        f"Add a {clause_type.replace('_', ' ').title()} clause to protect all parties."
                    ),
                    "legal_reference": "Indian Contract Act, 1872",
                })

        # Analyse each section for risks via LLM
        system_prompt = (
            "You are a senior Indian legal expert specialising in contract risk assessment. "
            "Identify potential legal risks with Indian law context."
        )

        BATCH_SIZE = 3
        risk_id_counter = 100

        for batch_start in range(0, len(classified_sections), BATCH_SIZE):
            batch = classified_sections[batch_start: batch_start + BATCH_SIZE]

            sections_text = []
            for s in batch:
                sections_text.append(
                    f"[{s['section_id']} — {s.get('clause_type', 'OTHER')}]\n"
                    f"{s['section_text'][:800]}"
                )

            user_prompt = f"""Analyse the following contract sections for legal risks relevant to Indian law.

{chr(10).join(sections_text)}

Identify ALL significant risks. For EACH risk return a JSON object in an array:
[
  {{
    "risk_id": "RISK_{risk_id_counter:03d}",
    "section_reference": "<section_id from above>",
    "risk_type": "<MISSING_CLAUSE|ONE_SIDED_TERMS|VAGUE_LANGUAGE|COMPLIANCE_RISK|FINANCIAL_RISK|TERMINATION_RISK>",
    "severity": "<🔴 HIGH|🟡 MEDIUM|🟢 LOW>",
    "description": "<clear description of the risk>",
    "specific_text": "<the exact problematic text excerpt, or empty string>",
    "recommendation": "<concrete suggestion to fix or negotiate>",
    "legal_reference": "<relevant Indian law reference or empty string>"
  }}
]

If no significant risks exist in these sections, return an empty array [].
"""
            try:
                batch_risks = self._llm_json_call(system_prompt, user_prompt, max_tokens=2000)
                if isinstance(batch_risks, list):
                    for r in batch_risks:
                        if isinstance(r, dict):
                            r["risk_id"] = f"RISK_{risk_id_counter:03d}"
                            risk_id_counter += 1
                            risks.append(r)
            except Exception as exc:
                logger.error("analyze_risks batch failed: %s", exc)

        return risks

    # ------------------------------------------------------------------
    # 4. Generate summary report
    # ------------------------------------------------------------------

    def generate_summary_report(
        self,
        metadata: Dict,
        classified_sections: List[Dict],
        risks: List[Dict],
    ) -> Dict:
        """
        Generate a comprehensive, structured contract summary.

        Args:
            metadata: Output from extract_key_metadata().
            classified_sections: Output from classify_clauses().
            risks: Output from analyze_risks().

        Returns:
            dict with executive_summary, key_terms, obligations, etc.
        """
        # Prepare concise section summaries to keep prompt manageable
        section_summaries = []
        for s in classified_sections[:20]:  # Cap at 20 sections
            section_summaries.append({
                "id": s["section_id"],
                "type": s.get("clause_type", "OTHER"),
                "title": s["section_title"],
                "excerpt": s["section_text"][:400],
            })

        risk_summary_data = {
            "total": len(risks),
            "high": sum(1 for r in risks if "HIGH" in r.get("severity", "")),
            "medium": sum(1 for r in risks if "MEDIUM" in r.get("severity", "")),
            "low": sum(1 for r in risks if "LOW" in r.get("severity", "")),
        }

        system_prompt = (
            "You are a senior Indian legal expert. Generate a comprehensive contract analysis "
            "summary based on the provided structured data."
        )

        user_prompt = f"""Based on this contract analysis data, generate a complete summary.

CONTRACT METADATA:
{json.dumps(metadata, indent=2)}

IDENTIFIED SECTIONS (sample):
{json.dumps(section_summaries, indent=2)}

RISK SUMMARY:
{json.dumps(risk_summary_data, indent=2)}

TOP RISKS:
{json.dumps(risks[:5], indent=2)}

Return a JSON object with EXACTLY these fields:
{{
  "executive_summary": "<3-5 sentence overview of the contract>",
  "key_terms": [
    {{"term": "<term name>", "details": "<description>", "section_ref": "<section id>"}}
  ],
  "obligations_party_a": ["<obligation 1>", "<obligation 2>"],
  "obligations_party_b": ["<obligation 1>", "<obligation 2>"],
  "key_dates_deadlines": [
    {{"date": "<date>", "event": "<description>", "section_ref": "<section>"}}
  ],
  "financial_summary": {{
    "total_value": "<value or Not specified>",
    "payment_schedule": "<description or Not specified>",
    "penalties": "<description or Not specified>"
  }},
  "risk_summary": {{
    "total_risks": {risk_summary_data['total']},
    "high_risks": {risk_summary_data['high']},
    "medium_risks": {risk_summary_data['medium']},
    "low_risks": {risk_summary_data['low']},
    "top_3_risks": ["<risk 1>", "<risk 2>", "<risk 3>"]
  }},
  "negotiation_points": ["<point 1>", "<point 2>", "<point 3>", "<point 4>", "<point 5>"],
  "overall_risk_score": <float 1.0-10.0>
}}"""

        try:
            result = self._llm_json_call(system_prompt, user_prompt, max_tokens=3000)
            if not isinstance(result, dict):
                raise ValueError("Expected dict response")
        except Exception as exc:
            logger.error("generate_summary_report failed: %s", exc)
            result = {
                "executive_summary": "Analysis completed. Please review the detailed sections.",
                "key_terms": [],
                "obligations_party_a": [],
                "obligations_party_b": [],
                "key_dates_deadlines": [],
                "financial_summary": {"total_value": "N/A", "payment_schedule": "N/A", "penalties": "N/A"},
                "risk_summary": {**risk_summary_data, "top_3_risks": []},
                "negotiation_points": [],
                "overall_risk_score": 5.0,
            }

        # Ensure risk_summary contains numeric values
        if "risk_summary" not in result:
            result["risk_summary"] = risk_summary_data
        result["risk_summary"]["total_risks"] = risk_summary_data["total"]
        result["risk_summary"]["high_risks"] = risk_summary_data["high"]
        result["risk_summary"]["medium_risks"] = risk_summary_data["medium"]
        result["risk_summary"]["low_risks"] = risk_summary_data["low"]
        result["contract_metadata"] = metadata

        return result

    # ------------------------------------------------------------------
    # 5. Compare contracts
    # ------------------------------------------------------------------

    def compare_contracts(
        self,
        doc1_sections: List[Dict],
        doc2_sections: List[Dict],
        doc1_name: str,
        doc2_name: str,
    ) -> Dict:
        """
        Compare two contracts and identify similarities and differences.

        Args:
            doc1_sections: Classified sections from contract 1.
            doc2_sections: Classified sections from contract 2.
            doc1_name: Display name for contract 1.
            doc2_name: Display name for contract 2.

        Returns:
            Comparison dict with common_clauses, only_in_doc1, only_in_doc2, key_differences.
        """
        # Build type-to-text mappings
        def _build_type_map(sections: List[Dict]) -> Dict[str, str]:
            tmap: Dict[str, str] = {}
            for s in sections:
                ct = s.get("clause_type", "OTHER")
                if ct not in tmap:
                    tmap[ct] = s["section_text"][:500]
            return tmap

        map1 = _build_type_map(doc1_sections)
        map2 = _build_type_map(doc2_sections)

        types1 = set(map1.keys())
        types2 = set(map2.keys())
        common = types1 & types2
        only1 = types1 - types2
        only2 = types2 - types1

        system_prompt = (
            "You are an expert legal analyst. Compare two contracts and highlight key differences "
            "from the perspective of an Indian legal professional."
        )

        common_data = {ct: {"doc1": map1[ct], "doc2": map2[ct]} for ct in list(common)[:8]}

        user_prompt = f"""Compare these two contracts: "{doc1_name}" vs "{doc2_name}".

CLAUSES IN BOTH:
{json.dumps(common_data, indent=2)}

ONLY IN {doc1_name}: {list(only1)}
ONLY IN {doc2_name}: {list(only2)}

Return JSON:
{{
  "common_clauses": [
    {{"clause_type": "<type>", "doc1_summary": "<summary>", "doc2_summary": "<summary>"}}
  ],
  "only_in_doc1": [
    {{"clause_type": "<type>", "summary": "<what this clause covers>"}}
  ],
  "only_in_doc2": [
    {{"clause_type": "<type>", "summary": "<what this clause covers>"}}
  ],
  "key_differences": [
    {{
      "clause_type": "<type>",
      "aspect": "<what differs>",
      "doc1_position": "<position in doc1>",
      "doc2_position": "<position in doc2>",
      "which_is_better": "<doc1|doc2|neutral>",
      "recommendation": "<suggestion>"
    }}
  ],
  "overall_comparison": "<paragraph summarising the overall comparison>"
}}"""

        try:
            result = self._llm_json_call(system_prompt, user_prompt, max_tokens=3000)
        except Exception as exc:
            logger.error("compare_contracts failed: %s", exc)
            result = {
                "common_clauses": [],
                "only_in_doc1": [{"clause_type": t, "summary": ""} for t in only1],
                "only_in_doc2": [{"clause_type": t, "summary": ""} for t in only2],
                "key_differences": [],
                "overall_comparison": "Comparison could not be completed due to an error.",
            }

        return result

    # ------------------------------------------------------------------
    # 6. Answer questions
    # ------------------------------------------------------------------

    def answer_question(
        self,
        question: str,
        relevant_chunks: List[Document],
        contract_metadata: Dict,
    ) -> Dict:
        """
        Answer a natural language question about the contract.

        Args:
            question: User's question string.
            relevant_chunks: Top-k vector store results.
            contract_metadata: Extracted contract metadata.

        Returns:
            dict with answer, confidence, source_sections, relevant_quotes, legal_note.
        """
        context_parts = []
        for i, doc in enumerate(relevant_chunks, 1):
            title = doc.metadata.get("section_title", f"Section {i}")
            sec_id = doc.metadata.get("section_id", "")
            context_parts.append(f"[{sec_id} — {title}]\n{doc.page_content[:600]}")

        context = "\n\n---\n\n".join(context_parts)

        system_prompt = (
            "You are a senior Indian legal expert providing contract analysis assistance. "
            "Answer questions accurately based ONLY on the provided contract text. "
            "Always include a legal disclaimer. Never fabricate information."
        )

        user_prompt = f"""Answer the following question about the contract based strictly on the provided context.

CONTRACT METADATA:
{json.dumps(contract_metadata, indent=2)}

RELEVANT CONTRACT SECTIONS:
{context}

QUESTION: {question}

Return JSON:
{{
  "answer": "<detailed answer to the question>",
  "confidence": "<HIGH|MEDIUM|LOW>",
  "source_sections": ["<section_id_1>", "<section_id_2>"],
  "relevant_quotes": ["<direct quote from contract 1>", "<direct quote 2>"],
  "legal_note": "This is AI-generated analysis and should not be considered legal advice. Please consult a qualified legal professional for specific legal guidance."
}}

If the answer cannot be found in the provided context, say so clearly and set confidence to LOW."""

        try:
            result = self._llm_json_call(system_prompt, user_prompt, max_tokens=2000)
            if not isinstance(result, dict):
                raise ValueError("Expected dict")
        except Exception as exc:
            logger.error("answer_question failed: %s", exc)
            result = {
                "answer": "I could not find a definitive answer in the provided contract sections.",
                "confidence": "LOW",
                "source_sections": [],
                "relevant_quotes": [],
                "legal_note": (
                    "This is AI-generated analysis and should not be considered legal advice. "
                    "Please consult a qualified legal professional."
                ),
            }

        return result
