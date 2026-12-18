"""PDF and CSV report generation utilities for FreshVision AI."""

from __future__ import annotations

import csv
import io
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def generate_csv_report(
    records: List[Dict[str, Any]],
    summary: Dict[str, Any],
) -> io.BytesIO:
    """Generate a UTF-8 CSV report containing summary statistics and inspection rows."""
    text_buffer = io.StringIO()
    writer = csv.writer(text_buffer)

    writer.writerow(["FreshVision AI - Food Freshness Inspection Report"])
    writer.writerow(["Generated At", datetime.now().strftime("%Y-%m-%d %H:%M:%S")])
    writer.writerow([])

    writer.writerow(["Summary Statistics"])
    writer.writerow(["Total Inspections", summary.get("total_inspections", 0)])
    writer.writerow(["Fresh Produce Count", summary.get("fresh_count", 0)])
    writer.writerow(["Rotten Produce Count", summary.get("rotten_count", 0)])
    writer.writerow(["Freshness Rate (%)", f"{summary.get('fresh_rate', 0.0):.2f}%"])
    writer.writerow(["Average Confidence (%)", f"{summary.get('avg_confidence', 0.0):.2f}%"])
    writer.writerow([])

    writer.writerow(
        [
            "Record ID",
            "Image Name",
            "Food Category",
            "Freshness Status",
            "Confidence (%)",
            "Inspection Date & Time",
        ]
    )
    for row in records:
        writer.writerow(
            [
                row.get("id", ""),
                row.get("image_name", ""),
                row.get("food_category", ""),
                row.get("freshness_status", ""),
                f"{float(row.get('confidence', 0.0)):.2f}",
                row.get("created_at", ""),
            ]
        )

    byte_buffer = io.BytesIO(text_buffer.getvalue().encode("utf-8-sig"))
    byte_buffer.seek(0)
    return byte_buffer


def generate_pdf_report(
    records: List[Dict[str, Any]],
    summary: Dict[str, Any],
    static_root: str,
    single_record: Optional[Dict[str, Any]] = None,
) -> io.BytesIO:
    """Generate a styled PDF inspection report using ReportLab."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36,
        title="FreshVision AI Inspection Report",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "FVTitle",
        parent=styles["Heading1"],
        fontSize=20,
        textColor=colors.HexColor("#14532d"),
        spaceAfter=6,
    )
    subtitle_style = ParagraphStyle(
        "FVSubtitle",
        parent=styles["Normal"],
        fontSize=10,
        textColor=colors.HexColor("#475569"),
        spaceAfter=14,
    )
    section_style = ParagraphStyle(
        "FVSection",
        parent=styles["Heading2"],
        fontSize=13,
        textColor=colors.HexColor("#166534"),
        spaceBefore=10,
        spaceAfter=8,
    )
    body_style = ParagraphStyle(
        "FVBody",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor("#1e293b"),
    )

    elements: List[Any] = []
    elements.append(Paragraph("FreshVision AI — Quality Inspection Report", title_style))
    elements.append(
        Paragraph(
            f"Intelligent Food Freshness Detection & Explainable AI Report | Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            subtitle_style,
        )
    )

    # Summary Statistics Table
    elements.append(Paragraph("Inspection Summary & Statistics", section_style))
    summary_data = [
        ["Metric", "Value", "Metric", "Value"],
        [
            "Total Images Inspected",
            str(summary.get("total_inspections", 0)),
            "Freshness Rate",
            f"{summary.get('fresh_rate', 0.0):.1f}%",
        ],
        [
            "Fresh Produce Count",
            str(summary.get("fresh_count", 0)),
            "Rotten Produce Count",
            str(summary.get("rotten_count", 0)),
        ],
        [
            "Average Confidence",
            f"{summary.get('avg_confidence', 0.0):.2f}%",
            "AI Model Architecture",
            "EfficientNet-B0 + Grad-CAM",
        ],
    ]
    summary_table = Table(summary_data, colWidths=[1.8 * inch, 1.5 * inch, 1.8 * inch, 1.8 * inch])
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#16a34a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f0fdf4")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#bbf7d0")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    elements.append(summary_table)
    elements.append(Spacer(1, 14))

    # If single record report, include visual images & Grad-CAM explanation
    if single_record is not None:
        elements.append(Paragraph("Visual Inspection & Grad-CAM Explainability", section_style))
        orig_abs = os.path.join(static_root, single_record.get("image_path", ""))
        heat_abs = os.path.join(static_root, single_record.get("heatmap_path") or "")

        img_cells: List[Any] = []
        caption_cells: List[str] = []
        if os.path.isfile(orig_abs):
            img_cells.append(RLImage(orig_abs, width=2.9 * inch, height=2.2 * inch, kind="proportional"))
            caption_cells.append("Uploaded Food Image")
        if heat_abs and os.path.isfile(heat_abs):
            img_cells.append(RLImage(heat_abs, width=2.9 * inch, height=2.2 * inch, kind="proportional"))
            caption_cells.append("Grad-CAM Activation Heatmap")

        if img_cells:
            visual_table = Table([img_cells, caption_cells], colWidths=[3.45 * inch] * len(img_cells))
            visual_table.setStyle(
                TableStyle(
                    [
                        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("FONTSIZE", (0, 1), (-1, 1), 8.5),
                        ("TEXTCOLOR", (0, 1), (-1, 1), colors.HexColor("#475569")),
                        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                        ("PADDING", (0, 0), (-1, -1), 6),
                    ]
                )
            )
            elements.append(visual_table)
            elements.append(Spacer(1, 10))

        explanation_text = single_record.get("explanation") or "No Grad-CAM explanation recorded."
        elements.append(Paragraph(f"<b>AI Explanation:</b> {explanation_text}", body_style))
        elements.append(Spacer(1, 14))

    # Detailed Records Table
    elements.append(Paragraph("Detailed Inspection Records", section_style))
    table_rows: List[List[Any]] = [
        ["ID", "Image Name", "Food Type", "Freshness", "Confidence", "Date & Time"]
    ]
    if not records:
        table_rows.append(["-", "No inspection records available", "-", "-", "-", "-"])
    else:
        for row in records:
            img_name = str(row.get("image_name", ""))
            if len(img_name) > 26:
                img_name = img_name[:23] + "..."
            table_rows.append(
                [
                    str(row.get("id", "")),
                    img_name,
                    str(row.get("food_category", "")),
                    str(row.get("freshness_status", "")),
                    f"{float(row.get('confidence', 0.0)):.2f}%",
                    str(row.get("created_at", "")),
                ]
            )

    records_table = Table(
        table_rows,
        colWidths=[0.45 * inch, 1.85 * inch, 1.2 * inch, 0.9 * inch, 0.9 * inch, 1.6 * inch],
        repeatRows=1,
    )
    table_style_cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#14532d")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("PADDING", (0, 0), (-1, -1), 5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
    ]

    for row_idx, row in enumerate(records, start=1):
        status = row.get("freshness_status")
        if status == "Fresh":
            table_style_cmds.append(("TEXTCOLOR", (3, row_idx), (3, row_idx), colors.HexColor("#15803d")))
            table_style_cmds.append(("FONTNAME", (3, row_idx), (3, row_idx), "Helvetica-Bold"))
        elif status == "Rotten":
            table_style_cmds.append(("TEXTCOLOR", (3, row_idx), (3, row_idx), colors.HexColor("#b91c1c")))
            table_style_cmds.append(("FONTNAME", (3, row_idx), (3, row_idx), "Helvetica-Bold"))

    records_table.setStyle(TableStyle(table_style_cmds))
    elements.append(records_table)

    doc.build(elements)
    buffer.seek(0)
    return buffer
