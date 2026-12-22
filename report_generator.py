"""
report_generator.py - Generates comprehensive, clinical-grade technical quality PDF reports
using ReportLab for X-Ray and CT scans.
Includes technical scores, defect tables, cut-off thresholds, decision gate, and academic disclaimers.
"""
import io
from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether, Image as RLImage
from reportlab.pdfgen import canvas
import numpy as np
from PIL import Image


class NumberedCanvas(canvas.Canvas):
    """Adds page numbers and footer disclaimer on all pages."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_footer(num_pages)
            canvas.Canvas.showPage(self)
        canvas.Canvas.save(self)

    def draw_footer(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#666666"))
        self.setStrokeColor(colors.HexColor("#dcdcdc"))
        self.setLineWidth(0.5)
        self.line(40, 42, 572, 42)

        footer_text = "PB86 AI Medical Image Quality Assessment | Academic Prototype | Non-Diagnostic Quality Audit"
        page_text = f"Page {self._pageNumber} of {page_count}"
        self.drawString(40, 30, footer_text)
        self.drawRightString(572, 30, page_text)
        self.restoreState()


def generate_pdf_report(analysis_result, scan_name="SCAN_ANONYMOUS", modality="xray", preview_bytes=None, heatmap_bytes=None):
    """
    analysis_result: dict returned by quality_engine.analyse()
    scan_name: string identifier
    modality: 'xray' or 'ct'
    preview_bytes: optional raw PNG bytes of the original scan
    heatmap_bytes: optional raw PNG bytes of the Grad-CAM heatmap overlay
    Returns: bytes of the PDF document
    """
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        leftMargin=40,
        rightMargin=40,
        topMargin=40,
        bottomMargin=55
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#1e293b")
    )
    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#64748b")
    )
    h2_style = ParagraphStyle(
        "ReportH2",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#0f172a"),
        spaceBefore=10,
        spaceAfter=6
    )
    body_style = ParagraphStyle(
        "ReportBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#334155")
    )
    badge_style = ParagraphStyle(
        "BadgeText",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=11,
        alignment=1,
        textColor=colors.white
    )

    story = []

    # Header block
    modality_label = "X-Ray (Projection Radiography)" if modality == "xray" else "Computed Tomography (CT Scan)"
    story.append(Paragraph("AI Medical Image Technical Quality Report", title_style))
    story.append(Paragraph(f"Project Batch PB86 &middot; Modality: <b>{modality_label}</b> &middot; System: Explainable Multi-Factor Quality Gate", subtitle_style))
    story.append(Spacer(1, 10))

    # Meta Info Table
    gate_decision = analysis_result.get("quality_gate", "Needs Review")
    gate_color = colors.HexColor("#15803d") if "Proceed" in gate_decision else colors.HexColor("#b91c1c")
    gate_bg = colors.HexColor("#dcfce7") if "Proceed" in gate_decision else colors.HexColor("#fee2e2")

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    meta_data = [
        [
            Paragraph(f"<b>Scan ID:</b> {scan_name}", body_style),
            Paragraph(f"<b>Dimensions:</b> {analysis_result.get('size', 'N/A')}", body_style),
            Paragraph(f"<b>Generated:</b> {now_str}", body_style)
        ],
        [
            Paragraph(f"<b>Decision:</b> <b>{'Good' if analysis_result.get('gate_status') == 'PASS' else 'Needs review'}</b>", body_style),
            Paragraph(f"<b>Features Analyzed:</b> {analysis_result.get('n_features', 134)} measurements", body_style),
            Paragraph(f"<b>Evaluation Model:</b> { {'mlp': 'MLP (134 measurements)', 'resnet18': 'ResNet-18 (experimental)', 'hybrid': 'MLP + ResNet-18 (experimental)'}.get(analysis_result.get('model_mode'), 'N/A') }", body_style)
        ]
    ]
    t_meta = Table(meta_data, colWidths=[180, 170, 182])
    t_meta.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(t_meta)
    story.append(Spacer(1, 12))

    # Quality Gate Banner
    gate_text = f"<b>QUALITY GATE AUDIT:</b> {gate_decision.upper()}"
    gate_sub = "Scan satisfies technical fidelity benchmarks and is cleared for downstream AI processing." if "Proceed" in gate_decision else "Scan flagged for technical quality anomalies. Sent to manual radiological review before analysis."
    banner_data = [
        [Paragraph(f"<font color='{gate_color.hexval()}'><b>{gate_text}</b></font><br/><font size=8.5 color='#334155'>{gate_sub}</font>", body_style)]
    ]
    t_gate = Table(banner_data, colWidths=[532])
    t_gate.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), gate_bg),
        ("BOX", (0, 0), (-1, -1), 1.5, gate_color),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("LEFTPADDING", (0, 0), (-1, -1), 12),
        ("RIGHTPADDING", (0, 0), (-1, -1), 12),
    ]))
    story.append(t_gate)
    story.append(Spacer(1, 12))

    # Images Section (Preview + Grad-CAM Heatmap side-by-side if provided)
    if preview_bytes and heatmap_bytes:
        img_w, img_h = 240, 180
        im1 = RLImage(io.BytesIO(preview_bytes), width=img_w, height=img_h)
        im2 = RLImage(io.BytesIO(heatmap_bytes), width=img_w, height=img_h)
        img_table = Table([
            [Paragraph("<b>Original Uploaded Scan</b>", body_style), Paragraph("<b>Explainability: Defect Attention Heatmap (Grad-CAM)</b>", body_style)],
            [im1, im2]
        ], colWidths=[266, 266])
        img_table.setStyle(TableStyle([
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(img_table)
        story.append(Spacer(1, 10))

    elif preview_bytes:
        story.append(Paragraph("<b>Original Uploaded Scan</b>", body_style))
        story.append(RLImage(io.BytesIO(preview_bytes), width=180, height=180))
        story.append(Spacer(1, 10))

    # Objective 1: Detected Defects Table
    story.append(Paragraph("Objective 1: Technical Quality Defect Classification", h2_style))
    defects_data = [
        ["Defect Category", "Quality Factor", "Confidence", "Cut-off", "Result", "Technical Explanation"]
    ]
    for d in analysis_result.get("defects", []):
        res_str = "PRESENT" if d.get("present") else "Not Found"
        res_color = "#b91c1c" if d.get("present") else "#15803d"
        p_pct = f"{d.get('probability', 0)*100:.1f}%"
        c_pct = f"{d.get('cutoff', 0)*100:.1f}%"
        defects_data.append([
            d.get("name", "N/A"),
            d.get("factor", "N/A"),
            p_pct,
            c_pct,
            Paragraph(f"<font color='{res_color}'><b>{res_str}</b></font>", body_style),
            Paragraph(d.get("what", ""), body_style)
        ])

    t_defects = Table(defects_data, colWidths=[110, 85, 55, 50, 65, 167])
    t_defects.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 8.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (2, 0), (4, -1), "CENTER"),
    ]))
    story.append(t_defects)
    story.append(Spacer(1, 12))

    # Objective 2: Multi-Factor Quality Scores
    story.append(Paragraph("Objective 2: Multi-Factor Quality Assessment Breakdown", h2_style))
    factor_rows = [
        ["Quality Factor", "Result", "Effect on Decision"]
    ]
    for d in analysis_result.get("defects", []):
        factor_rows.append([
            d.get("factor", "N/A"),
            "Problem found" if d.get("present") else "OK",
            "Sends the scan for review" if d.get("present") else "None"
        ])

    t_factors = Table(factor_rows, colWidths=[200, 132, 200])
    t_factors.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 8.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (1, 0), (2, -1), "CENTER"),
    ]))
    story.append(t_factors)
    story.append(Spacer(1, 10))

    # Key Measurements Table
    measurements = analysis_result.get("measurements", [])
    if measurements:
        story.append(Paragraph("Key Quantitative Image Feature Measurements (Subset of 134 Extracted)", h2_style))
        meas_data = [
            ["Measurement Feature", "Computed Value", "Normal Reference Range*", "Status"]
        ]
        for m in measurements[:6]:
            status_txt = "NORMAL" if m.get("normal") else "DEVIANT"
            status_col = "#15803d" if m.get("normal") else "#b91c1c"
            meas_data.append([
                m.get("label", "N/A"),
                f"{m.get('value', 0):.4f}",
                f"{m.get('lo', 0):.4f} &ndash; {m.get('hi', 0):.4f}",
                Paragraph(f"<font color='{status_col}'><b>{status_txt}</b></font>", body_style)
            ])
        t_meas = Table(meas_data, colWidths=[180, 110, 140, 102])
        t_meas.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#334155")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 8.5),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("ALIGN", (1, 0), (3, -1), "CENTER"),
        ]))
        story.append(t_meas)
        story.append(Spacer(1, 10))

    # Disclaimer Block
    disclaimer_html = (
        "<b>IMPORTANT TECHNICAL NOTICE &amp; DISCLAIMER:</b><br/>"
        "This report was generated by the PB86 AI Medical Image Technical Quality Assessment prototype. "
        "This system evaluates exclusively <b>technical acquisition parameters</b> (such as motion smearing, exposure, "
        "patient positioning, anatomic clipping, and foreign object artefacts) to safeguard downstream automated algorithms. "
        "<b>A technical quality result of 'Good' indicates high acquisition fidelity; it DOES NOT indicate clinical or pathological normalcy. "
        "This software is an academic engineering demonstration and is NOT certified for diagnostic or clinical decision-making.</b>"
    )
    t_disc = Table([[Paragraph(disclaimer_html, body_style)]], colWidths=[532])
    t_disc.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fef3c7")),
        ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#f59e0b")),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
    ]))
    story.append(t_disc)

    doc.build(story, canvasmaker=NumberedCanvas)
    return buf.getvalue()
