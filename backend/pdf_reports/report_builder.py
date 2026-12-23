"""
PDF and DOCX report generation for artwork analysis.
"""
from datetime import datetime
from pathlib import Path
from typing import List, Literal, Optional, Tuple
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from backend.core.config import settings
from backend.core.logging import log
from backend.core.models import AnalysisResult

CONFIDENCE_LABELS = {"low": "niedrig", "medium": "mittel", "high": "hoch"}
CONDITION_NOTE = "Hinweise aus dem Foto. Spiegelungen und Rahmen können sie verfälschen."
FOOTER = (
    "Automatisch erstellt vom Gemäldeagenten. Echtheit, Material und Wert "
    "brauchen die Prüfung durch eine Fachperson."
)


def _euro(amount: float) -> str:
    """Format an amount the German way."""
    return f"{amount:,.0f} €".replace(",", ".")


def _yes_no(value: bool) -> str:
    return "auffällig" if value else "unauffällig"


def header_lines(result: AnalysisResult) -> List[Tuple[str, str]]:
    """Origin of the analysis."""
    lines = [
        ("Analyse-ID", result.analysis_id or "nicht gespeichert"),
        ("Analysiert am", result.metadata.created_at.strftime("%d.%m.%Y %H:%M:%S UTC")),
        ("Quelle", result.metadata.source),
        ("KI-Modell", model_text(result)),
    ]
    if result.metadata.notes:
        lines.append(("Notizen", result.metadata.notes))
    return lines


def model_text(result: AnalysisResult) -> str:
    """Whether a model result is behind the analysis."""
    if result.model.state == "ready":
        return f"{result.model.name} (Revision {result.model.revision or 'unbekannt'})"
    if result.model.state == "error":
        return "bei diesem Bild fehlgeschlagen, Stil und Künstler nicht bestimmt"
    return "nicht verfügbar, Stil und Künstler nicht bestimmt"


def valuation_lines(result: AnalysisResult) -> List[Tuple[str, str]]:
    """Market value, shared by both formats so they cannot differ."""
    valuation = result.valuation
    if valuation.status == "open":
        return [
            ("Marktwert", "Marktwert offen"),
            ("Vergleichsverkäufe", str(valuation.comparable_sales)),
            ("Begründung", valuation.rationale),
        ]
    return [
        ("Geschätzter Marktwert", _euro(valuation.estimated_value)),
        ("Spanne", f"{_euro(valuation.min)} bis {_euro(valuation.max)}"),
        ("Konfidenz", CONFIDENCE_LABELS[valuation.confidence]),
        ("Vergleichsverkäufe", str(valuation.comparable_sales)),
        ("Begründung", valuation.rationale),
    ]


def condition_lines(result: AnalysisResult) -> List[Tuple[str, str]]:
    """Condition hints from the photo."""
    condition = result.condition
    return [
        ("Craquelé", _yes_no(condition.craquele)),
        ("Vergilbung", _yes_no(condition.yellowing)),
        ("Flecken", _yes_no(condition.stains)),
        ("Auffälligkeit gesamt", f"{condition.damage_score:.0%}"),
        ("Beobachtung", condition.notes),
        ("Hinweis", CONDITION_NOTE),
    ]


def provenance_lines(result: AnalysisResult) -> List[Tuple[str, str]]:
    """Provenance research."""
    lines = [("Ergebnis", result.provenance.notes)]
    if result.provenance.auction_history:
        lines.append(("Auktionseinträge", str(len(result.provenance.auction_history))))
    return lines


def style_lines(result: AnalysisResult) -> List[Tuple[str, str]]:
    """Style and epoch, or the statement that there is none."""
    style = result.style_estimation
    if style is None:
        return [("Ergebnis", "nicht bestimmt")]
    return [("Epoche", style.epoch), ("Stil", style.style), ("Ähnlichkeit", f"{style.confidence:.0%}")]


def authenticity_text(result: AnalysisResult) -> str:
    """Authenticity indicators. The signature is never checked so far."""
    if result.authenticity_score is None:
        return "Nicht bewertet. Signatur ungeprüft."
    return f"Indikatorwert {result.authenticity_score}/100. Signatur ungeprüft."


class ReportBuilder:
    """
    Generates professional PDF and DOCX reports for artwork analysis.
    """

    def __init__(self, output_dir: Optional[Path] = None):
        """
        Initialize report builder.

        Args:
            output_dir: Directory for saving reports
        """
        self.output_dir = output_dir or settings.resolve_path(settings.REPORT_OUTPUT_DIR)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_report(
        self,
        analysis_result: AnalysisResult,
        output_path: Optional[str] = None,
        format: Literal["pdf", "docx"] = "pdf",
        include_image: bool = True
    ) -> str:
        """
        Generate a complete artwork analysis report.

        Args:
            analysis_result: Complete analysis result
            output_path: Custom output path (optional)
            format: Report format ('pdf' or 'docx')
            include_image: Whether to include the artwork image

        Returns:
            Path to generated report file
        """
        log.info(f"Generating {format.upper()} report...")

        if format == "pdf":
            return self._generate_pdf(analysis_result, output_path, include_image)
        elif format == "docx":
            return self._generate_docx(analysis_result, output_path, include_image)
        else:
            raise ValueError(f"Unsupported format: {format}")

    def _generate_pdf(
        self,
        analysis_result: AnalysisResult,
        output_path: Optional[str],
        include_image: bool
    ) -> str:
        """Generate PDF report using ReportLab."""
        # Determine output path
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = self.output_dir / f"artwork_analysis_{timestamp}.pdf"
        else:
            output_path = Path(output_path)

        # Create PDF document
        doc = SimpleDocTemplate(
            str(output_path),
            pagesize=A4,
            rightMargin=72,
            leftMargin=72,
            topMargin=72,
            bottomMargin=18,
        )

        # Container for PDF elements
        elements = []

        # Styles
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=24,
            textColor=colors.HexColor('#2C3E50'),
            spaceAfter=30,
            alignment=1  # Center
        )

        heading_style = ParagraphStyle(
            'CustomHeading',
            parent=styles['Heading2'],
            fontSize=16,
            textColor=colors.HexColor('#34495E'),
            spaceAfter=12,
            spaceBefore=12
        )

        # Title
        elements.append(Paragraph("Bildanalyse", title_style))
        elements.append(Spacer(1, 0.2 * inch))

        # Metadata
        elements.append(Paragraph(self._markup(header_lines(analysis_result)), styles['Normal']))
        elements.append(Spacer(1, 0.3 * inch))

        # Image (if available and requested)
        if include_image and Path(analysis_result.image_path).exists():
            try:
                img = Image(analysis_result.image_path, width=4*inch, height=3*inch)
                elements.append(img)
                elements.append(Spacer(1, 0.3 * inch))
            except Exception as e:
                log.warning(f"Could not include image in report: {e}")

        # Style & Epoch
        elements.append(Paragraph("Stil und Epoche", heading_style))
        style_data = [list(line) for line in style_lines(analysis_result)]
        style_table = Table(style_data, colWidths=[2*inch, 3.5*inch])
        style_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#ECF0F1')),
            ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
            ('GRID', (0, 0), (-1, -1), 1, colors.grey)
        ]))
        elements.append(style_table)
        elements.append(Spacer(1, 0.2 * inch))

        # Artist Candidates
        elements.append(Paragraph("Künstlervergleich", heading_style))
        if analysis_result.artist_candidates:
            artist_data = [["Künstler", "Ähnlichkeit", "Epoche/Stil"]]
            for candidate in analysis_result.artist_candidates[:5]:
                artist_data.append([
                    candidate.name,
                    f"{candidate.similarity:.1%}",
                    f"{candidate.epoch or ''} / {candidate.style or ''}"
                ])

            artist_table = Table(artist_data, colWidths=[2.5*inch, 1.5*inch, 1.5*inch])
            artist_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#3498DB')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 9),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
                ('GRID', (0, 0), (-1, -1), 1, colors.grey)
            ]))
            elements.append(artist_table)
        else:
            elements.append(Paragraph("Kein belastbarer Kandidat.", styles['Normal']))

        elements.append(Spacer(1, 0.2 * inch))

        # Authenticity
        elements.append(Paragraph("Echtheitsindikatoren", heading_style))
        elements.append(Paragraph(authenticity_text(analysis_result), styles['Normal']))
        elements.append(Spacer(1, 0.1 * inch))

        # Condition
        elements.append(Paragraph("Zustandsauffälligkeiten auf dem Foto", heading_style))
        condition_data = [
            [label, Paragraph(escape(text), styles['Normal'])]
            for label, text in condition_lines(analysis_result)
        ]
        condition_table = Table(condition_data, colWidths=[2*inch, 3.5*inch])
        condition_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#ECF0F1')),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 1, colors.grey),
            ('VALIGN', (0, 0), (-1, -1), 'TOP')
        ]))
        elements.append(condition_table)
        elements.append(Spacer(1, 0.2 * inch))

        # Valuation
        elements.append(Paragraph("Marktwert", heading_style))
        elements.append(Paragraph(self._markup(valuation_lines(analysis_result)), styles['Normal']))
        elements.append(Spacer(1, 0.2 * inch))

        # Provenance
        elements.append(Paragraph("Provenienz", heading_style))
        elements.append(Paragraph(self._markup(provenance_lines(analysis_result)), styles['Normal']))

        # Footer
        elements.append(Spacer(1, 0.5 * inch))
        elements.append(Paragraph(f"<i>{FOOTER}</i>", styles['Italic']))

        # Build PDF
        doc.build(elements)

        log.info(f"PDF report generated: {output_path}")
        return str(output_path)

    def _generate_docx(
        self,
        analysis_result: AnalysisResult,
        output_path: Optional[str],
        include_image: bool
    ) -> str:
        """Generate DOCX report using python-docx."""
        from docx import Document
        from docx.shared import Inches, Pt, RGBColor
        from docx.enum.text import WD_ALIGN_PARAGRAPH

        # Determine output path
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = self.output_dir / f"artwork_analysis_{timestamp}.docx"
        else:
            output_path = Path(output_path)

        # Create document
        doc = Document()

        # Title
        title = doc.add_heading('Bildanalyse', 0)
        title.alignment = WD_ALIGN_PARAGRAPH.CENTER

        # Metadata
        self._add_lines(doc, header_lines(analysis_result))

        doc.add_paragraph()  # Spacer

        # Image
        if include_image and Path(analysis_result.image_path).exists():
            try:
                doc.add_picture(analysis_result.image_path, width=Inches(4))
                doc.add_paragraph()
            except Exception as e:
                log.warning(f"Could not include image in DOCX: {e}")

        # Style & Epoch
        doc.add_heading('Stil und Epoche', 1)
        self._add_lines(doc, style_lines(analysis_result))

        # Artist Matching
        doc.add_heading('Künstlervergleich', 1)
        if analysis_result.artist_candidates:
            artist_table = doc.add_table(rows=len(analysis_result.artist_candidates[:5])+1, cols=3)
            artist_table.style = 'Light Grid Accent 1'
            artist_table.rows[0].cells[0].text = 'Künstler'
            artist_table.rows[0].cells[1].text = 'Ähnlichkeit'
            artist_table.rows[0].cells[2].text = 'Epoche/Stil'

            for i, candidate in enumerate(analysis_result.artist_candidates[:5], 1):
                artist_table.rows[i].cells[0].text = candidate.name
                artist_table.rows[i].cells[1].text = f"{candidate.similarity:.1%}"
                artist_table.rows[i].cells[2].text = f"{candidate.epoch or ''} / {candidate.style or ''}"
        else:
            doc.add_paragraph('Kein belastbarer Kandidat.')

        # Authenticity
        doc.add_heading('Echtheitsindikatoren', 1)
        doc.add_paragraph(authenticity_text(analysis_result))

        # Condition
        doc.add_heading('Zustandsauffälligkeiten auf dem Foto', 1)
        self._add_lines(doc, condition_lines(analysis_result))

        # Valuation
        doc.add_heading('Marktwert', 1)
        self._add_lines(doc, valuation_lines(analysis_result))

        # Provenance
        doc.add_heading('Provenienz', 1)
        self._add_lines(doc, provenance_lines(analysis_result))

        # Footer
        footer_para = doc.add_paragraph()
        footer_para.add_run(FOOTER).italic = True

        # Save
        doc.save(str(output_path))

        log.info(f"DOCX report generated: {output_path}")
        return str(output_path)

    @staticmethod
    def _markup(lines: List[Tuple[str, str]]) -> str:
        """
        Turn label/text pairs into ReportLab markup.

        The text is escaped: notes may contain characters or tags that
        ReportLab would otherwise interpret, including references to files.
        """
        return "<br/>".join(f"<b>{escape(label)}:</b> {escape(text)}" for label, text in lines)

    @staticmethod
    def _add_lines(doc, lines: List[Tuple[str, str]]):
        """Add label/text pairs to a DOCX document."""
        for label, text in lines:
            paragraph = doc.add_paragraph()
            paragraph.add_run(f"{label}: ").bold = True
            paragraph.add_run(text)


# Global report builder instance
report_builder = ReportBuilder()
