"""
PDF Report Generator for ContractIQ
Generates professional PDF reports using fpdf2.
"""

import io
import logging
from datetime import datetime
from typing import Dict, List, Optional

from fpdf import FPDF, XPos, YPos

logger = logging.getLogger(__name__)

# Colour palette
DARK_NAVY = (15, 23, 42)
BRAND_BLUE = (59, 130, 246)
LIGHT_GREY_BG = (248, 250, 252)
WHITE = (255, 255, 255)
RED = (239, 68, 68)
YELLOW = (245, 158, 11)
GREEN = (34, 197, 94)
TEXT_DARK = (30, 41, 59)
TEXT_MID = (100, 116, 139)


class ContractReportGenerator:
    """
    Generates a professional, multi-page PDF analysis report for a legal contract.
    Uses fpdf2 — lightweight, no heavy dependencies.
    """

    def __init__(self) -> None:
        """Initialise the report generator."""
        self.font_family = "Helvetica"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate_pdf_report(
        self,
        summary: Dict,
        risks: List[Dict],
        metadata: Dict,
        output_path: Optional[str] = None,
    ) -> bytes:
        """
        Generate a complete, professional PDF contract analysis report.

        Args:
            summary: Output from ContractAnalyzer.generate_summary_report().
            risks: Output from ContractAnalyzer.analyze_risks().
            metadata: Output from ContractAnalyzer.extract_key_metadata().
            output_path: Optional file path to save PDF (not used by Streamlit flow).

        Returns:
            PDF content as bytes.
        """
        pdf = _ReportPDF(orientation="P", unit="mm", format="A4")
        pdf.set_auto_page_break(auto=True, margin=20)
        pdf.set_margins(15, 15, 15)

        # -- Cover Page --
        pdf.add_page()
        _draw_cover(pdf, summary, metadata)

        # -- Table of Contents + Executive Summary --
        pdf.add_page()
        _draw_executive_summary(pdf, summary, metadata)

        # -- Clause Map --
        pdf.add_page()
        _draw_clause_map(pdf, summary)

        # -- Risk Assessment --
        if risks:
            pdf.add_page()
            _draw_risk_assessment(pdf, risks, summary)

        # -- Obligations --
        pdf.add_page()
        _draw_obligations(pdf, summary)

        # -- Financial Summary --
        pdf.add_page()
        _draw_financial_summary(pdf, summary)

        # -- Recommendations --
        pdf.add_page()
        _draw_recommendations(pdf, summary)

        # -- Disclaimer --
        pdf.add_page()
        _draw_disclaimer(pdf)

        raw_bytes = pdf.output()
        if isinstance(raw_bytes, bytearray):
            raw_bytes = bytes(raw_bytes)

        if output_path:
            with open(output_path, "wb") as f:
                f.write(raw_bytes)

        return raw_bytes


# ======================================================================
# Internal FPDF subclass with helpers
# ======================================================================

class _ReportPDF(FPDF):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._page_shown = 0

    def header(self):
        if self.page_no() <= 1:
            return  # Cover page has its own header
        self.set_fill_color(*DARK_NAVY)
        self.rect(0, 0, 210, 10, "F")
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(*WHITE)
        self.set_xy(15, 2)
        self.cell(0, 6, "⚖ ContractIQ — AI Legal Contract Analyzer", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_text_color(*TEXT_DARK)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(*TEXT_MID)
        self.cell(
            0, 10,
            f"Page {self.page_no()} | ContractIQ — AI analysis, not legal advice. "
            "Consult a qualified lawyer.",
            align="C",
        )
        self.set_text_color(*TEXT_DARK)


# ======================================================================
# Page drawing functions
# ======================================================================

def _safe_text(text: str, max_len: int = 500) -> str:
    """Safely convert any value to string and cap length."""
    if text is None:
        return "N/A"
    s = str(text)
    return s[:max_len] if len(s) > max_len else s


def _draw_cover(pdf: _ReportPDF, summary: Dict, metadata: Dict) -> None:
    """Render the cover page."""
    # Full-page dark background
    pdf.set_fill_color(*DARK_NAVY)
    pdf.rect(0, 0, 210, 297, "F")

    # Brand bar
    pdf.set_fill_color(*BRAND_BLUE)
    pdf.rect(0, 0, 210, 35, "F")

    # Logo / title
    pdf.set_text_color(*WHITE)
    pdf.set_font("Helvetica", "B", 28)
    pdf.set_xy(15, 8)
    pdf.cell(0, 14, "ContractIQ", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_font("Helvetica", "", 13)
    pdf.set_xy(15, 24)
    pdf.cell(0, 6, "AI-Powered Legal Contract Analyzer", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    # Main report title box
    pdf.set_fill_color(30, 41, 59)
    pdf.rect(15, 55, 180, 60, "F")
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_text_color(*WHITE)
    pdf.set_xy(20, 65)
    pdf.multi_cell(170, 10, "Contract Analysis Report", align="C")

    # Contract type
    contract_type = _safe_text(metadata.get("contract_type", "Legal Agreement"))
    pdf.set_font("Helvetica", "", 13)
    pdf.set_xy(20, 90)
    pdf.cell(170, 8, contract_type, align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    # Metadata grid
    y = 130
    parties = metadata.get("parties", [])
    if parties:
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(150, 200, 255)
        pdf.set_xy(15, y)
        pdf.cell(0, 7, "PARTIES INVOLVED", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        y += 8
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(*WHITE)
        for party in parties[:4]:
            name = _safe_text(party.get("name", ""))
            role = _safe_text(party.get("role", ""))
            pdf.set_xy(15, y)
            pdf.cell(0, 6, f"  {role}: {name}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            y += 6

    y += 5
    items = [
        ("Effective Date", metadata.get("effective_date", "Not specified")),
        ("Governing Law", metadata.get("governing_law", "Not specified")),
        ("Jurisdiction", metadata.get("jurisdiction", "Not specified")),
        ("Execution Status", metadata.get("execution_status", "Unknown")),
    ]
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(150, 200, 255)
    pdf.set_xy(15, y)
    pdf.cell(0, 7, "KEY DETAILS", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    y += 8
    for label, value in items:
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(*WHITE)
        pdf.set_xy(15, y)
        pdf.cell(50, 6, f"{label}:", new_x=XPos.RIGHT)
        pdf.set_font("Helvetica", "I", 10)
        pdf.cell(120, 6, _safe_text(value), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        y += 6

    # Risk score badge
    risk_score = float(summary.get("overall_risk_score", 5.0))
    if risk_score <= 3:
        score_colour = GREEN
        score_label = "LOW RISK"
    elif risk_score <= 6:
        score_colour = YELLOW
        score_label = "MEDIUM RISK"
    else:
        score_colour = RED
        score_label = "HIGH RISK"

    pdf.set_fill_color(*score_colour)
    pdf.rect(140, 218, 55, 30, "F")
    pdf.set_font("Helvetica", "B", 22)
    pdf.set_text_color(*DARK_NAVY)
    pdf.set_xy(140, 222)
    pdf.cell(55, 12, f"{risk_score:.1f}/10", align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "B", 8)
    pdf.set_xy(140, 234)
    pdf.cell(55, 6, score_label, align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_text_color(*WHITE)

    # Date of analysis
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(150, 150, 150)
    pdf.set_xy(15, 255)
    pdf.cell(0, 5, f"Date of Analysis: {datetime.utcnow().strftime('%d %B %Y')}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    # Disclaimer at bottom
    pdf.set_fill_color(239, 68, 68)
    pdf.rect(0, 278, 210, 19, "F")
    pdf.set_font("Helvetica", "B", 8)
    pdf.set_text_color(*WHITE)
    pdf.set_xy(15, 282)
    pdf.multi_cell(
        180, 5,
        "⚠ DISCLAIMER: This report is AI-generated and for informational purposes only. "
        "It does NOT constitute legal advice. Please consult a qualified legal professional.",
        align="C",
    )


def _section_header(pdf: _ReportPDF, title: str) -> None:
    """Draw a styled section header bar."""
    pdf.set_fill_color(*BRAND_BLUE)
    pdf.set_text_color(*WHITE)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 9, f"  {title}", fill=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_text_color(*TEXT_DARK)
    pdf.ln(3)


def _draw_executive_summary(pdf: _ReportPDF, summary: Dict, metadata: Dict) -> None:
    """Page 2: Table of contents + executive summary."""
    pdf.set_y(14)
    _section_header(pdf, "📋 Table of Contents")

    toc_items = [
        ("1", "Executive Summary", "2"),
        ("2", "Clause Analysis Map", "3"),
        ("3", "Risk Assessment", "4–5"),
        ("4", "Obligations Summary", "6"),
        ("5", "Financial Summary", "7"),
        ("6", "Recommendations", "8"),
        ("7", "Legal Disclaimer", "9"),
    ]
    pdf.set_font("Helvetica", "", 10)
    for num, item, page in toc_items:
        pdf.set_x(15)
        pdf.cell(10, 7, num + ".", new_x=XPos.RIGHT)
        pdf.cell(140, 7, item, new_x=XPos.RIGHT)
        pdf.cell(20, 7, page, align="R", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        # dotted rule
        pdf.set_draw_color(*TEXT_MID)
        pdf.line(25, pdf.get_y() - 1, 170, pdf.get_y() - 1)

    pdf.ln(5)
    _section_header(pdf, "📝 Executive Summary")

    exec_summary = _safe_text(summary.get("executive_summary", "No summary available."))
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 6, exec_summary)
    pdf.ln(4)

    # Risk stats
    rs = summary.get("risk_summary", {})
    pdf.set_fill_color(*LIGHT_GREY_BG)
    pdf.rect(15, pdf.get_y(), 180, 28, "F")
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_x(15)
    pdf.cell(60, 8, f"  🔴 High: {rs.get('high_risks', 0)}", new_x=XPos.RIGHT)
    pdf.cell(60, 8, f"🟡 Medium: {rs.get('medium_risks', 0)}", align="C", new_x=XPos.RIGHT)
    pdf.cell(60, 8, f"🟢 Low: {rs.get('low_risks', 0)}", align="R", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_x(15)
    pdf.cell(0, 6, f"  Total Risks Identified: {rs.get('total_risks', 0)}  |  "
              f"Overall Risk Score: {summary.get('overall_risk_score', 'N/A')}/10",
              new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.ln(4)

    # Contract metadata table
    _section_header(pdf, "📄 Contract Metadata")
    rows = [
        ("Contract Type", _safe_text(metadata.get("contract_type", "N/A"))),
        ("Effective Date", _safe_text(metadata.get("effective_date", "N/A"))),
        ("Expiry Date", _safe_text(metadata.get("expiry_date", "N/A"))),
        ("Governing Law", _safe_text(metadata.get("governing_law", "N/A"))),
        ("Jurisdiction", _safe_text(metadata.get("jurisdiction", "N/A"))),
        ("Contract Value", _safe_text(metadata.get("contract_value", "N/A"))),
        ("Currency", _safe_text(metadata.get("currency", "N/A"))),
        ("Renewal Terms", _safe_text(metadata.get("renewal_terms", "N/A"))),
        ("Execution Status", _safe_text(metadata.get("execution_status", "N/A"))),
    ]
    pdf.set_font("Helvetica", "", 9)
    alt = False
    for label, value in rows:
        if alt:
            pdf.set_fill_color(*LIGHT_GREY_BG)
            pdf.cell(60, 6, "  " + label, fill=True, new_x=XPos.RIGHT)
            pdf.cell(120, 6, value, fill=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        else:
            pdf.cell(60, 6, "  " + label, new_x=XPos.RIGHT)
            pdf.cell(120, 6, value, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        alt = not alt


def _draw_clause_map(pdf: _ReportPDF, summary: Dict) -> None:
    """Page 3: Clause analysis map."""
    pdf.set_y(14)
    _section_header(pdf, "🗺 Clause Analysis Map")

    key_terms = summary.get("key_terms", [])
    clause_types = [
        "DEFINITIONS", "SCOPE_OF_WORK", "PAYMENT_TERMS", "CONFIDENTIALITY",
        "INTELLECTUAL_PROPERTY", "TERMINATION", "INDEMNIFICATION", "LIABILITY_LIMITATION",
        "NON_COMPETE", "NON_SOLICITATION", "DISPUTE_RESOLUTION", "FORCE_MAJEURE",
        "GOVERNING_LAW", "REPRESENTATIONS_WARRANTIES", "DATA_PROTECTION",
        "INSURANCE", "AMENDMENT", "ASSIGNMENT", "NOTICES", "GENERAL_PROVISIONS",
    ]

    found_types = {kt.get("term", "").upper().replace(" ", "_") for kt in key_terms}

    pdf.set_font("Helvetica", "", 9)
    col_w = 85
    cols = 2
    row = 0
    col = 0

    for ct in clause_types:
        x = 15 + col * (col_w + 10)
        y = pdf.get_y() if col == 0 else pdf.get_y()

        present = any(ct in ft or ft in ct for ft in found_types)
        if present:
            status = "✅ Present"
            bg = (220, 252, 231)
        else:
            status = "❌ Missing"
            bg = (254, 226, 226)

        pdf.set_fill_color(*bg)
        label = ct.replace("_", " ").title()
        if col == 0:
            cur_y = pdf.get_y()
            pdf.cell(col_w, 7, f"  {label}", fill=True, new_x=XPos.RIGHT)
            pdf.cell(col_w, 7, status, fill=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        col += 1
        if col >= cols:
            col = 0


def _draw_risk_assessment(pdf: _ReportPDF, risks: List[Dict], summary: Dict) -> None:
    """Pages 4-5: Risk assessment detail."""
    pdf.set_y(14)
    _section_header(pdf, "🚨 Risk Assessment")

    rs = summary.get("risk_summary", {})
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(
        0, 7,
        f"Total: {rs.get('total_risks', len(risks))}  |  "
        f"High: {rs.get('high_risks', 0)}  |  "
        f"Medium: {rs.get('medium_risks', 0)}  |  "
        f"Low: {rs.get('low_risks', 0)}",
        new_x=XPos.LMARGIN, new_y=YPos.NEXT,
    )
    pdf.ln(3)

    # Sort by severity
    order = {"🔴 HIGH": 0, "🟡 MEDIUM": 1, "🟢 LOW": 2}
    sorted_risks = sorted(risks, key=lambda r: order.get(r.get("severity", "🟢 LOW"), 2))

    for risk in sorted_risks:
        sev = risk.get("severity", "🟢 LOW")
        if "HIGH" in sev:
            bg, border = (254, 226, 226), RED
        elif "MEDIUM" in sev:
            bg, border = (254, 243, 199), YELLOW
        else:
            bg, border = (220, 252, 231), GREEN

        y_start = pdf.get_y()
        pdf.set_fill_color(*bg)
        pdf.set_draw_color(*border)
        pdf.set_line_width(0.5)

        # Header row
        pdf.set_font("Helvetica", "B", 9)
        pdf.cell(0, 7, f"  {sev}  |  {risk.get('risk_type', 'RISK')}  |  "
                  f"Ref: {risk.get('section_reference', 'N/A')}", fill=True,
                  new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        # Description
        pdf.set_font("Helvetica", "", 8)
        desc = _safe_text(risk.get("description", ""), 300)
        pdf.set_fill_color(*bg)
        pdf.multi_cell(0, 5, f"  Description: {desc}", fill=True)

        # Recommendation
        rec = _safe_text(risk.get("recommendation", ""), 300)
        pdf.multi_cell(0, 5, f"  Recommendation: {rec}", fill=True)

        # Legal reference
        legal_ref = _safe_text(risk.get("legal_reference", ""))
        if legal_ref and legal_ref != "N/A":
            pdf.multi_cell(0, 5, f"  Legal Reference: {legal_ref}", fill=True)

        pdf.set_line_width(0.2)
        pdf.set_draw_color(200, 200, 200)
        pdf.ln(2)


def _draw_obligations(pdf: _ReportPDF, summary: Dict) -> None:
    """Page 6: Obligations summary."""
    pdf.set_y(14)
    _section_header(pdf, "✅ Obligations Summary")

    party_a = summary.get("obligations_party_a", [])
    party_b = summary.get("obligations_party_b", [])

    col_w = 88

    pdf.set_font("Helvetica", "B", 10)
    pdf.set_fill_color(*BRAND_BLUE)
    pdf.set_text_color(*WHITE)
    pdf.cell(col_w, 8, "  Party A Obligations", fill=True, new_x=XPos.RIGHT)
    pdf.cell(4, 8, "", new_x=XPos.RIGHT)  # gap
    pdf.cell(col_w, 8, "  Party B Obligations", fill=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_text_color(*TEXT_DARK)

    max_rows = max(len(party_a), len(party_b), 1)
    for i in range(max_rows):
        a_text = _safe_text(party_a[i], 200) if i < len(party_a) else ""
        b_text = _safe_text(party_b[i], 200) if i < len(party_b) else ""
        bg = LIGHT_GREY_BG if i % 2 == 0 else WHITE

        pdf.set_fill_color(*bg)
        pdf.set_font("Helvetica", "", 8)
        y_before = pdf.get_y()

        # Save x positions
        left_x = 15
        right_x = 15 + col_w + 4

        # Draw left column
        pdf.set_xy(left_x, y_before)
        pdf.multi_cell(col_w, 5, f"  {i + 1}. {a_text}", fill=True)
        y_after_a = pdf.get_y()

        # Draw right column at same y_before
        pdf.set_xy(right_x, y_before)
        pdf.multi_cell(col_w, 5, f"  {i + 1}. {b_text}", fill=True)
        y_after_b = pdf.get_y()

        pdf.set_y(max(y_after_a, y_after_b))
        pdf.ln(1)


def _draw_financial_summary(pdf: _ReportPDF, summary: Dict) -> None:
    """Page 7: Financial terms."""
    pdf.set_y(14)
    _section_header(pdf, "💰 Financial Summary")

    fin = summary.get("financial_summary", {})
    rows = [
        ("Contract Value", fin.get("total_value", "Not specified")),
        ("Payment Schedule", fin.get("payment_schedule", "Not specified")),
        ("Penalties / Damages", fin.get("penalties", "Not specified")),
    ]

    pdf.set_font("Helvetica", "B", 10)
    alt = False
    for label, value in rows:
        pdf.set_fill_color(*LIGHT_GREY_BG if alt else WHITE)
        pdf.cell(70, 8, f"  {label}", fill=alt, new_x=XPos.RIGHT)
        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(120, 8, _safe_text(value, 300), fill=alt)
        alt = not alt
        pdf.set_font("Helvetica", "B", 10)

    pdf.ln(5)
    _section_header(pdf, "📅 Key Dates & Deadlines")

    dates = summary.get("key_dates_deadlines", [])
    if dates:
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_fill_color(*BRAND_BLUE)
        pdf.set_text_color(*WHITE)
        pdf.cell(40, 7, "  Date", fill=True, new_x=XPos.RIGHT)
        pdf.cell(110, 7, "Event", fill=True, new_x=XPos.RIGHT)
        pdf.cell(30, 7, "Section", fill=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_text_color(*TEXT_DARK)

        for i, entry in enumerate(dates):
            bg = LIGHT_GREY_BG if i % 2 == 0 else WHITE
            pdf.set_fill_color(*bg)
            pdf.set_font("Helvetica", "", 8)
            pdf.cell(40, 6, _safe_text(entry.get("date", "N/A"), 40), fill=True, new_x=XPos.RIGHT)
            pdf.cell(110, 6, _safe_text(entry.get("event", ""), 100), fill=True, new_x=XPos.RIGHT)
            pdf.cell(30, 6, _safe_text(entry.get("section_ref", ""), 30), fill=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    else:
        pdf.set_font("Helvetica", "I", 9)
        pdf.cell(0, 7, "  No specific dates identified.", new_x=XPos.LMARGIN, new_y=YPos.NEXT)


def _draw_recommendations(pdf: _ReportPDF, summary: Dict) -> None:
    """Page 8: Negotiation points and recommendations."""
    pdf.set_y(14)
    _section_header(pdf, "🎯 Negotiation Points & Recommendations")

    points = summary.get("negotiation_points", [])
    if points:
        for i, point in enumerate(points, 1):
            pdf.set_fill_color(*LIGHT_GREY_BG if i % 2 == 0 else WHITE)
            pdf.set_font("Helvetica", "B", 9)
            pdf.set_x(15)
            pdf.cell(8, 7, f"{i}.", new_x=XPos.RIGHT)
            pdf.set_font("Helvetica", "", 9)
            pdf.multi_cell(167, 7, _safe_text(point, 400), fill=(i % 2 == 0))
            pdf.ln(1)
    else:
        pdf.set_font("Helvetica", "I", 9)
        pdf.cell(0, 7, "  No specific negotiation points identified.", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.ln(5)
    _section_header(pdf, "🔝 Top Risks Requiring Immediate Attention")

    top3 = summary.get("risk_summary", {}).get("top_3_risks", [])
    if top3:
        pdf.set_font("Helvetica", "", 9)
        for i, risk_text in enumerate(top3, 1):
            pdf.set_x(15)
            pdf.cell(8, 6, f"{i}.", new_x=XPos.RIGHT)
            pdf.multi_cell(167, 6, _safe_text(risk_text, 300))
            pdf.ln(1)
    else:
        pdf.set_font("Helvetica", "I", 9)
        pdf.cell(0, 7, "  See risk assessment section for details.", new_x=XPos.LMARGIN, new_y=YPos.NEXT)


def _draw_disclaimer(pdf: _ReportPDF) -> None:
    """Last page: full legal disclaimer."""
    pdf.set_y(14)
    _section_header(pdf, "⚠ Legal Disclaimer")

    disclaimer_text = """
IMPORTANT LEGAL DISCLAIMER

This Contract Analysis Report has been generated entirely by an artificial intelligence system
("ContractIQ") and is provided for informational and educational purposes only.

1. NOT LEGAL ADVICE
   This report does NOT constitute legal advice, legal opinion, or a substitute for advice
   from a qualified legal professional. The analysis presented herein should not be relied
   upon as such.

2. NO ATTORNEY-CLIENT RELATIONSHIP
   Use of ContractIQ or receipt of this report does not create an attorney-client
   relationship between you and any individual or entity associated with ContractIQ.

3. LIMITATIONS OF AI ANALYSIS
   AI-generated analysis may be incomplete, inaccurate, or outdated. The system has
   limited understanding of the full legal, factual, or contextual circumstances
   surrounding any contract.

4. INDIAN LAW CONTEXT
   References to Indian law provisions (Indian Contract Act, 1872; IT Act, 2000; etc.)
   are general in nature and may not reflect the latest judicial interpretations,
   amendments, or state-specific variations.

5. CONSULT A LEGAL PROFESSIONAL
   You should always consult a qualified advocate or legal professional licensed in
   the relevant jurisdiction before acting on any contract, entering into any
   agreement, or making any legal decision.

6. CONFIDENTIALITY
   Uploaded documents are processed locally. ContractIQ does not guarantee absolute
   data security or confidentiality.

7. NO LIABILITY
   ContractIQ, its developers, and associated parties shall not be liable for any
   loss, damage, or legal consequences arising from reliance on this report.

By using this report, you acknowledge and agree to this disclaimer in its entirety.

Powered by ContractIQ | Built with Groq AI (Llama 3.3 70B) | ChromaDB Vector Storage
"""
    pdf.set_font("Helvetica", "", 9)
    pdf.set_fill_color(*LIGHT_GREY_BG)
    pdf.rect(15, pdf.get_y(), 180, 220, "F")
    pdf.set_x(15)
    pdf.multi_cell(180, 5, disclaimer_text.strip())
