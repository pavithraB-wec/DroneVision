"""
Report Generation Module
==========================
Generates downloadable PDF and Excel reports summarizing detection
results for a single uploaded image. CSV export is handled directly
in app.py since it's a one-liner with the csv module.

Libraries:
- reportlab  -> PDF generation
- openpyxl   -> Excel generation
"""

import io
from datetime import datetime

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image as RLImage
)

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill


def generate_pdf_report(image, detections):
    """
    Build a PDF summary report for one image's detection results.

    Args:
        image: Image model instance
        detections: list of Detection model instances

    Returns:
        io.BytesIO: in-memory PDF file ready for send_file()
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4)
    styles = getSampleStyleSheet()
    elements = []

    # --- Title -------------------------------------------------------
    elements.append(Paragraph("DroneVision AI - Detection Report", styles['Title']))
    elements.append(Spacer(1, 12))

    # --- Image metadata -----------------------------------------------
    meta = [
        f"Image Name: {image.image_name}",
        f"Upload Date: {image.upload_date.strftime('%Y-%m-%d %H:%M')}",
        f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
    ]
    for line in meta:
        elements.append(Paragraph(line, styles['Normal']))
    elements.append(Spacer(1, 12))

    # --- Annotated image (if available) --------------------------------
    if image.result_path:
        try:
            elements.append(RLImage(image.result_path, width=400, height=300))
            elements.append(Spacer(1, 12))
        except Exception:
            pass  # if image can't be embedded, skip silently

    # --- Detection table -------------------------------------------------
    data = [['Object Type', 'Count', 'Avg Confidence']]
    total = 0
    for d in detections:
        data.append([d.object_name.title(), str(d.count), f"{d.confidence_score * 100:.1f}%"])
        total += d.count
    data.append(['TOTAL OBJECTS', str(total), ''])

    table = Table(data, colWidths=[200, 100, 120])
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2E7D32')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTNAME', (0, -1), (-1, -1), 'Helvetica-Bold'),
        ('BACKGROUND', (0, -1), (-1, -1), colors.HexColor('#E8F5E9')),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('ALIGN', (1, 0), (-1, -1), 'CENTER'),
        ('ROWBACKGROUNDS', (0, 1), (-1, -2), [colors.white, colors.HexColor('#F5F5F5')]),
    ]))
    elements.append(table)

    doc.build(elements)
    buffer.seek(0)
    return buffer


def generate_excel_report(image, detections):
    """
    Build an Excel (.xlsx) summary report for one image's detection results.

    Args:
        image: Image model instance
        detections: list of Detection model instances

    Returns:
        io.BytesIO: in-memory Excel file ready for send_file()
    """
    wb = Workbook()
    ws = wb.active
    ws.title = "Detection Report"

    # --- Header section --------------------------------------------------
    ws['A1'] = 'DroneVision AI - Detection Report'
    ws['A1'].font = Font(size=14, bold=True, color='FFFFFF')
    ws['A1'].fill = PatternFill(start_color='2E7D32', fill_type='solid')
    ws.merge_cells('A1:C1')

    ws['A2'] = 'Image Name:'
    ws['B2'] = image.image_name
    ws['A3'] = 'Upload Date:'
    ws['B3'] = image.upload_date.strftime('%Y-%m-%d %H:%M')
    ws['A4'] = 'Report Generated:'
    ws['B4'] = datetime.now().strftime('%Y-%m-%d %H:%M')

    # --- Table header -------------------------------------------------------
    header_row = 6
    headers = ['Object Type', 'Count', 'Avg Confidence (%)']
    for col, h in enumerate(headers, start=1):
        cell = ws.cell(row=header_row, column=col, value=h)
        cell.font = Font(bold=True, color='FFFFFF')
        cell.fill = PatternFill(start_color='4CAF50', fill_type='solid')

    # --- Data rows -------------------------------------------------------
    total = 0
    row = header_row + 1
    for d in detections:
        ws.cell(row=row, column=1, value=d.object_name.title())
        ws.cell(row=row, column=2, value=d.count)
        ws.cell(row=row, column=3, value=round(d.confidence_score * 100, 1))
        total += d.count
        row += 1

    # --- Total row ---------------------------------------------------------
    ws.cell(row=row, column=1, value='TOTAL OBJECTS').font = Font(bold=True)
    ws.cell(row=row, column=2, value=total).font = Font(bold=True)

    # --- Column widths -------------------------------------------------------
    ws.column_dimensions['A'].width = 25
    ws.column_dimensions['B'].width = 12
    ws.column_dimensions['C'].width = 20

    buffer = io.BytesIO()
    wb.save(buffer)
    buffer.seek(0)
    return buffer
