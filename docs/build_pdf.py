"""Render the course design report and the README into PDF files with reportlab.

The sandbox used during development blocks browser-based HTML-to-PDF printing, so this
module contains a small Markdown -> reportlab Platypus renderer (headings, paragraphs,
inline code/bold/italic, bullet & numbered lists, tables, images with captions,
fenced code blocks and block quotes).

Usage:
    python docs/build_pdf.py            # builds both deliverables
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / ".pylibs"):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from PIL import Image as PILImage  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import mm  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.pdfgen import canvas  # noqa: E402
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether,  # noqa: E402
                                PageBreak, PageTemplate, Paragraph, Preformatted,
                                Spacer, Table, TableStyle)
from reportlab.platypus.flowables import HRFlowable  # noqa: E402

BT = chr(96)
FENCE = BT * 3
FONT_DIR = Path(r"C:\Windows\Fonts")
NAVY = colors.HexColor("#10365c")
GREY = colors.HexColor("#5a6672")
LIGHT = colors.HexColor("#e8eef5")
GRID = colors.HexColor("#c9d2dc")
CODE_BG = colors.HexColor("#f3f5f8")

S = {}
CJK_AVAILABLE = False


def register_fonts() -> None:
    global CJK_AVAILABLE
    pdfmetrics.registerFont(TTFont("Body", str(FONT_DIR / "arial.ttf")))
    pdfmetrics.registerFont(TTFont("Body-Bold", str(FONT_DIR / "arialbd.ttf")))
    pdfmetrics.registerFont(TTFont("Body-Italic", str(FONT_DIR / "ariali.ttf")))
    pdfmetrics.registerFont(TTFont("Body-BoldItalic", str(FONT_DIR / "arialbi.ttf")))
    pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold",
                                  italic="Body-Italic", boldItalic="Body-BoldItalic")
    pdfmetrics.registerFont(TTFont("Mono", str(FONT_DIR / "consola.ttf")))
    pdfmetrics.registerFont(TTFont("Mono-Bold", str(FONT_DIR / "consolab.ttf")))
    pdfmetrics.registerFontFamily("Mono", normal="Mono", bold="Mono-Bold",
                                  italic="Mono", boldItalic="Mono-Bold")
    try:
        pdfmetrics.registerFont(TTFont("CJK", str(FONT_DIR / "msyh.ttc"), subfontIndex=0))
        pdfmetrics.registerFont(TTFont("CJK-Bold", str(FONT_DIR / "msyhbd.ttc"), subfontIndex=0))
        pdfmetrics.registerFontFamily("CJK", normal="CJK", bold="CJK-Bold",
                                      italic="CJK", boldItalic="CJK-Bold")
        CJK_AVAILABLE = True
    except Exception as exc:  # pragma: no cover
        print("[warn] CJK font unavailable:", exc)

    S.update({
        "h1": ParagraphStyle("h1", fontName="Body-Bold", fontSize=15.5, leading=19,
                             textColor=NAVY, spaceBefore=10, spaceAfter=5),
        "h2": ParagraphStyle("h2", fontName="Body-Bold", fontSize=12.5, leading=15.5,
                             textColor=NAVY, spaceBefore=11, spaceAfter=3),
        "h3": ParagraphStyle("h3", fontName="Body-Bold", fontSize=10.6, leading=13.5,
                             textColor=NAVY, spaceBefore=7, spaceAfter=2),
        "h4": ParagraphStyle("h4", fontName="Body-BoldItalic", fontSize=9.8, leading=12.5,
                             textColor=colors.HexColor("#22405c"), spaceBefore=5, spaceAfter=1),
        "body": ParagraphStyle("body", fontName="Body", fontSize=9.4, leading=13.2,
                               alignment=TA_JUSTIFY, spaceAfter=3.2),
        "bullet": ParagraphStyle("bullet", fontName="Body", fontSize=9.4, leading=13.0,
                                 leftIndent=11, bulletIndent=2, alignment=TA_JUSTIFY, spaceAfter=1.6),
        "quote": ParagraphStyle("quote", fontName="Body-Italic", fontSize=9.0, leading=12.6,
                                leftIndent=9, rightIndent=6, textColor=colors.HexColor("#333333"),
                                backColor=colors.HexColor("#f4f7fb"), borderPadding=(4, 4, 4, 4),
                                spaceBefore=4, spaceAfter=5),
        "code": ParagraphStyle("code", fontName="Mono", fontSize=7.3, leading=9.6,
                               backColor=CODE_BG, borderColor=GRID, borderWidth=0.5,
                               borderPadding=5, textColor=colors.HexColor("#1c2733"),
                               spaceBefore=3, spaceAfter=5),
        "caption": ParagraphStyle("caption", fontName="Body-Italic", fontSize=8.0, leading=10.4,
                                  alignment=TA_CENTER, textColor=GREY, spaceBefore=2, spaceAfter=8),
        "cell": ParagraphStyle("cell", fontName="Body", fontSize=7.7, leading=9.8, alignment=TA_LEFT),
        "cell_r": ParagraphStyle("cell_r", fontName="Body", fontSize=7.7, leading=9.8, alignment=TA_RIGHT),
        "head": ParagraphStyle("head", fontName="Body-Bold", fontSize=7.8, leading=10, textColor=NAVY),
        # cover page styles
        "cover_uni": ParagraphStyle("cover_uni", fontName="Body-Bold", fontSize=17, leading=22,
                                    alignment=TA_CENTER, textColor=NAVY, spaceAfter=4),
        "cover_sub": ParagraphStyle("cover_sub", fontName="Body", fontSize=11.5, leading=15,
                                    alignment=TA_CENTER, textColor=GREY, spaceAfter=2),
        "cover_course": ParagraphStyle("cover_course", fontName="Body-Bold", fontSize=13, leading=17,
                                       alignment=TA_CENTER, textColor=colors.HexColor("#333333")),
        "cover_title": ParagraphStyle("cover_title", fontName="Body-Bold", fontSize=21, leading=27,
                                      alignment=TA_CENTER, textColor=NAVY),
        "cover_kind": ParagraphStyle("cover_kind", fontName="Body", fontSize=12.5, leading=17,
                                     alignment=TA_CENTER, textColor=GREY),
        "cover_label": ParagraphStyle("cover_label", fontName="Body", fontSize=11.5, leading=18,
                                      alignment=TA_RIGHT, textColor=colors.HexColor("#444444")),
        "cover_value": ParagraphStyle("cover_value", fontName="Body-Bold", fontSize=11.5, leading=18,
                                      alignment=TA_LEFT, textColor=colors.black),
        "doc_title": ParagraphStyle("doc_title", fontName="Body-Bold", fontSize=16, leading=20,
                                    alignment=TA_LEFT, textColor=NAVY),
    })


CJK_RE = re.compile(r"([\u2e80-\u9fff\u3000-\u303f\uff00-\uffef]+)")


def _esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def inline(text: str) -> str:
    """Convert markdown inline syntax to reportlab paragraph markup."""
    code_pat = re.compile(BT + r"([^" + BT + r"]+)" + BT)
    placeholders = []

    def keep_code(m):
        placeholders.append('<font face="Mono" size="8.3" color="#1f3b57">' + _esc(m.group(1)) + "</font>")
        return "\x00%d\x00" % (len(placeholders) - 1)

    text = code_pat.sub(keep_code, text)
    text = _esc(text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)",
                  r'<link href="\2" color="#10365c"><u>\1</u></link>', text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<![\w*])\*([^*\n]+)\*(?![\w*])", r"<i>\1</i>", text)
    for i, html in enumerate(placeholders):
        text = text.replace("\x00%d\x00" % i, html)
    if CJK_AVAILABLE:
        text = CJK_RE.sub(r'<font face="CJK">\1</font>', text)
    return text


def _is_block_start(line: str) -> bool:
    s = line.strip()
    return (not s or s.startswith("#") or s.startswith(FENCE) or s.startswith("|")
            or s.startswith(">") or s in ("---", "***", "___")
            or re.match(r"^[-*]\s+", s) or re.match(r"^\d+[.)]\s+", s)
            or re.match(r"^!\[.*?\]\(.*?\)$", s))


def _make_image(path: Path, caption: str, max_w_mm: float = 172.0, max_h_mm: float = 135.0):
    if not path.exists():
        return Paragraph("<i>[missing figure: %s]</i>" % _esc(str(path)), S["caption"])
    with PILImage.open(path) as im:
        w, h = im.size
    width = max_w_mm * mm
    height = width * h / w
    if height > max_h_mm * mm:
        height = max_h_mm * mm
        width = height * w / h
    img = Image(str(path), width=width, height=height)
    img.hAlign = "CENTER"
    els = [img]
    if caption:
        els.append(Paragraph(inline(caption), S["caption"]))
    return KeepTogether(els)


def _split_row(line: str):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _make_table(rows, total_width_mm: float = 172.0):
    ncol = len(rows[0])
    rows = [r + [""] * (ncol - len(r)) for r in rows]
    data = [[Paragraph(inline(c) if ri else inline(c), S["head"] if ri == 0 else S["cell"])
             for c in row] for ri, row in enumerate(rows)]
    lens = []
    for j in range(ncol):
        longest = max(len(re.sub(r"[*" + BT + r"]", "", str(r[j]))) for r in rows)
        lens.append(max(5, min(longest, 46)))
    total = sum(lens)
    widths = [total_width_mm * mm * l / total for l in lens]
    table = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), LIGHT),
        ("GRID", (0, 0), (-1, -1), 0.4, GRID),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 2.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7f9fb")]),
    ]))
    return table


def md_to_flowables(md_text: str, base_dir: Path):
    flow = []
    lines = md_text.splitlines()
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()

        if stripped.startswith(FENCE):
            i += 1
            buf = []
            while i < n and not lines[i].strip().startswith(FENCE):
                buf.append(lines[i])
                i += 1
            i += 1
            flow.append(Preformatted("\n".join(buf), S["code"]))
            continue

        m = re.match(r"^!\[(.*?)\]\((.*?)\)\s*$", stripped)
        if m:
            caption, path = m.group(1), m.group(2)
            flow.append(_make_image((base_dir / path).resolve(), caption))
            i += 1
            continue

        m = re.match(r"^(#{1,4})\s+(.*)$", line)
        if m:
            level = len(m.group(1))
            flow.append(Paragraph(inline(m.group(2)), S["h%d" % level]))
            if level == 1:
                flow.append(HRFlowable(width="100%", thickness=1.1, color=NAVY,
                                       spaceBefore=1, spaceAfter=6))
            i += 1
            continue

        if stripped in ("---", "***", "___"):
            flow.append(Spacer(1, 1.5 * mm))
            flow.append(HRFlowable(width="100%", thickness=0.6, color=GRID, spaceAfter=4))
            i += 1
            continue

        if stripped.startswith("|") and i + 1 < n and re.match(r"^\s*\|[\s:\-|]+\|\s*$", lines[i + 1]):
            rows = [_split_row(line)]
            i += 2
            while i < n and lines[i].strip().startswith("|"):
                rows.append(_split_row(lines[i]))
                i += 1
            flow.append(_make_table(rows))
            flow.append(Spacer(1, 2 * mm))
            continue

        mb = re.match(r"^(\s*)[-*]\s+(.*)$", line)
        mn = re.match(r"^(\s*)(\d+[.)])\s+(.*)$", line)
        if mb or mn:
            indent = len((mb or mn).group(1))
            text = mb.group(2) if mb else mn.group(3)
            bullet = "\u2022" if mb else mn.group(2)
            style = S["bullet"]
            if indent >= 2:
                style = ParagraphStyle("bullet_indent", parent=S["bullet"],
                                       leftIndent=S["bullet"].leftIndent + 10,
                                       bulletIndent=S["bullet"].bulletIndent + 10)
            flow.append(Paragraph(inline(text), style, bulletText=bullet))
            i += 1
            continue

        if stripped.startswith(">"):
            buf = []
            while i < n and lines[i].strip().startswith(">"):
                buf.append(lines[i].strip().lstrip(">").strip())
                i += 1
            flow.append(Paragraph(inline(" ".join(buf)), S["quote"]))
            continue

        if not stripped:
            i += 1
            continue

        buf = [stripped]
        i += 1
        while i < n and lines[i].strip() and not _is_block_start(lines[i]):
            buf.append(lines[i].strip())
            i += 1
        flow.append(Paragraph(inline(" ".join(buf)), S["body"]))
    return flow


def _cover(meta: dict):
    els = [Spacer(1, 20 * mm)]
    els.append(Paragraph(meta["university"], S["cover_uni"]))
    els.append(Paragraph(meta["school_major"], S["cover_sub"]))
    els.append(Spacer(1, 28 * mm))
    els.append(Paragraph(meta["course"], S["cover_course"]))
    els.append(Spacer(1, 8 * mm))
    els.append(Paragraph(meta["title"], S["cover_title"]))
    els.append(Spacer(1, 5 * mm))
    els.append(Paragraph(meta["kind"], S["cover_kind"]))
    els.append(Spacer(1, 30 * mm))
    rows = [[Paragraph(inline(str(k)), S["cover_label"]), Paragraph(inline(str(v)), S["cover_value"])]
            for k, v in meta["rows"]]
    table = Table(rows, colWidths=[30 * mm, 105 * mm], hAlign="CENTER")
    style = [("VALIGN", (0, 0), (-1, -1), "BOTTOM"),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
             ("TOPPADDING", (0, 0), (-1, -1), 3)]
    for r in range(len(rows)):
        style.append(("LINEBELOW", (1, r), (1, r), 0.6, colors.HexColor("#9aa7b4")))
    table.setStyle(TableStyle(style))
    els.append(table)
    els.append(Spacer(1, 30 * mm))
    els.append(Paragraph(meta["footer"], S["caption"]))
    return els


def _numbered_canvas(footer_left: str, skip_first: bool):
    class NumberedCanvas(canvas.Canvas):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._saved = []

        def showPage(self):
            self._saved.append(dict(self.__dict__))
            self._startPage()

        def save(self):
            total = len(self._saved)
            for state in self._saved:
                self.__dict__.update(state)
                self._footer(total)
                super().showPage()
            super().save()

        def _footer(self, total: int):
            if skip_first and self._pageNumber == 1:
                return
            self.saveState()
            self.setStrokeColor(GRID)
            self.setLineWidth(0.5)
            self.line(18 * mm, 12.5 * mm, A4[0] - 18 * mm, 12.5 * mm)
            self.setFont("Body", 7.6)
            self.setFillColor(GREY)
            self.drawString(18 * mm, 8.6 * mm, footer_left)
            self.drawRightString(A4[0] - 18 * mm, 8.6 * mm,
                                 "Page %d of %d" % (self._pageNumber, total))
            self.restoreState()

    return NumberedCanvas


def build_pdf(markdown_text: str, out_path: Path, footer_left: str, meta: dict | None = None,
              doc_title: str | None = None) -> Path:
    if not S:
        register_fonts()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = BaseDocTemplate(str(out_path), pagesize=A4,
                          leftMargin=18 * mm, rightMargin=18 * mm,
                          topMargin=15 * mm, bottomMargin=19 * mm,
                          title=(meta or {}).get("title", doc_title or "Document"),
                          author=(meta or {}).get("author", ""))
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="main",
                  leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    doc.addPageTemplates([PageTemplate(id="main", frames=[frame])])
    story = []
    if meta:
        story.extend(_cover(meta))
        story.append(PageBreak())
    if doc_title:
        story.append(Paragraph(doc_title, S["doc_title"]))
        story.append(HRFlowable(width="100%", thickness=1.1, color=NAVY, spaceBefore=2, spaceAfter=8))
    story.extend(md_to_flowables(markdown_text, ROOT))
    doc.build(story, canvasmaker=_numbered_canvas(footer_left, skip_first=bool(meta)))
    print(f"[pdf] wrote {out_path} ({out_path.stat().st_size / 1024:.0f} KB)")
    return out_path
