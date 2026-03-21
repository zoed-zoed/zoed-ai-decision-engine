from __future__ import annotations
from typing import List, Tuple
from io import BytesIO
from datetime import datetime
from docx import Document
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


def export_docx(title: str, sections: List[Tuple[str, List[str]]]) -> bytes:
    doc = Document()
    doc.add_heading(title, level=1)
    doc.add_paragraph(f"Generated at {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    for heading, lines in sections:
        doc.add_heading(heading, level=2)
        for line in lines:
            doc.add_paragraph(str(line), style="List Bullet")
    bio = BytesIO()
    doc.save(bio)
    return bio.getvalue()


def export_pdf(title: str, sections: List[Tuple[str, List[str]]]) -> bytes:
    bio = BytesIO()
    c = canvas.Canvas(bio, pagesize=A4)
    _, h = A4
    x, y = 50, h - 60
    c.setFont("Helvetica-Bold", 16)
    c.drawString(x, y, title)
    y -= 24
    c.setFont("Helvetica", 10)
    c.drawString(x, y, f"Generated at {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    y -= 18
    for heading, lines in sections:
        if y < 120:
            c.showPage()
            y = h - 60
        c.setFont("Helvetica-Bold", 12)
        c.drawString(x, y, heading)
        y -= 16
        c.setFont("Helvetica", 10)
        for line in lines:
            if y < 80:
                c.showPage()
                y = h - 60
                c.setFont("Helvetica", 10)
            s = str(line)
            max_chars = 95
            chunks = [s[i:i + max_chars] for i in range(0, len(s), max_chars)]
            for ch in chunks:
                c.drawString(x + 10, y, f"- {ch}")
                y -= 14
    c.save()
    return bio.getvalue()
