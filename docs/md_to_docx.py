#!/usr/bin/env python3
"""把 docs/TECH_GUIDE.md 转成排版好的 DOCX（供再导出 PDF）。

用 python-docx 手工排版：A4、中文微软雅黑、标题层级、表格样式、代码块底纹。
Markdown 解析器只覆盖这份文档用到的语法（标题/段落/列表/表格/代码块/引用/链接）。
"""
from __future__ import annotations

import os
import re
import sys

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "TECH_GUIDE.md")
OUT = os.path.join(HERE, "TECH_GUIDE.docx")

CN_FONT = "微软雅黑"
MONO_FONT = "Consolas"


def set_font(run, name: str, size: float | None = None,
             bold: bool | None = None, color: RGBColor | None = None):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    if size:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if color is not None:
        run.font.color.rgb = color


def add_hyperlink(paragraph, text: str, url: str):
    part = paragraph.part
    r_id = part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)
    new_run = OxmlElement("w:r")
    rPr = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "2563EB")
    rPr.append(color)
    u = OxmlElement("w:u")
    u.set(qn("w:val"), "single")
    rPr.append(u)
    new_run.append(rPr)
    t = OxmlElement("w:t")
    t.text = text
    t.set(qn("xml:space"), "preserve")
    new_run.append(t)
    hyperlink.append(new_run)
    paragraph._p.append(hyperlink)


INLINE = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`|\[[^\]]+\]\([^)]+\))")


def add_inline(paragraph, text: str, size: float = 10.5, color: RGBColor | None = None):
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            r = paragraph.add_run(part[2:-2]); set_font(r, CN_FONT, size, bold=True, color=color)
        elif part.startswith("`") and part.endswith("`"):
            r = paragraph.add_run(part[1:-1]); set_font(r, MONO_FONT, size - 0.5)
        elif part.startswith("[") and "](" in part and part.endswith(")"):
            label, url = part[1:-1].split("](", 1)
            add_hyperlink(paragraph, label, url)
        else:
            r = paragraph.add_run(part); set_font(r, CN_FONT, size, color=color)


def shade(paragraph, fill: str):
    pPr = paragraph._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    pPr.append(shd)


def parse(md: str):
    """产出 (kind, payload) 列表。"""
    blocks = []
    lines = md.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]

        if line.startswith("```"):
            i += 1
            buf = []
            while i < len(lines) and not lines[i].startswith("```"):
                buf.append(lines[i]); i += 1
            blocks.append(("code", "\n".join(buf)))
            i += 1
            continue

        m = re.match(r"^(#{1,3})\s+(.*)$", line)
        if m:
            blocks.append(("h%d" % len(m.group(1)), m.group(2)))
            i += 1
            continue

        if line.strip() == "---":
            blocks.append(("hr", None)); i += 1; continue

        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not re.fullmatch(r"[\s:\-|]+", lines[i].strip()):
                    rows.append(cells)
                i += 1
            blocks.append(("table", rows)); continue

        if line.startswith(">"):
            buf = []
            while i < len(lines) and lines[i].startswith(">"):
                buf.append(lines[i].lstrip(">").strip()); i += 1
            blocks.append(("quote", " ".join(buf))); continue

        if re.match(r"^\s*[-*]\s+", line):
            buf = []
            while i < len(lines) and re.match(r"^\s*[-*]\s+", lines[i]):
                buf.append(re.sub(r"^\s*[-*]\s+", "", lines[i])); i += 1
            blocks.append(("ul", buf)); continue

        if re.match(r"^\s*\d+\.\s+", line):
            buf = []
            while i < len(lines) and re.match(r"^\s*\d+\.\s+", lines[i]):
                buf.append(re.sub(r"^\s*\d+\.\s+", "", lines[i])); i += 1
            blocks.append(("ol", buf)); continue

        if not line.strip():
            i += 1; continue

        buf = []
        while i < len(lines) and lines[i].strip() and not re.match(r"^(#{1,3}\s|```|\||>|---|[-*]\s|\d+\.\s)", lines[i]):
            buf.append(lines[i].strip()); i += 1
        blocks.append(("p", " ".join(buf)))
    return blocks


def build_doc():
    text = open(SRC, encoding="utf-8").read()
    m = re.match(r"^#\s+(.+?)\s*$", text, re.M)
    title = m.group(1) if m else "技术文档"
    if m:
        text = text[:m.start()] + text[m.end():]
    blocks = parse(text)

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    for attr in ("top_margin", "bottom_margin"):
        setattr(sec, attr, Cm(2.0))
    sec.left_margin = sec.right_margin = Cm(1.9)

    normal = doc.styles["Normal"]
    normal.font.name = CN_FONT
    normal.font.size = Pt(10.5)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), CN_FONT)
    normal.paragraph_format.line_spacing = 1.4
    normal.paragraph_format.space_after = Pt(4)

    for style_name, size in (("Heading 1", 16), ("Heading 2", 13)):
        st = doc.styles[style_name]
        st.font.name = CN_FONT; st.font.size = Pt(size); st.font.bold = True
        st.font.color.rgb = RGBColor(0x1F, 0x23, 0x28)
        st._element.rPr.rFonts.set(qn("w:eastAsia"), CN_FONT)

    # 封面标题
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = p.add_run(title); set_font(r, CN_FONT, 22, bold=True)
    p = doc.add_paragraph()
    r = p.add_run("K8s 中文文档 RAG · 项目技术文档")
    set_font(r, CN_FONT, 9.5, color=RGBColor(0x6B, 0x72, 0x80))

    # 目录（纯文本标题清单）
    heads = [(k, v) for k, v in blocks if k in ("h1", "h2")]
    if heads:
        p = doc.add_paragraph(); r = p.add_run("目录"); set_font(r, CN_FONT, 12, bold=True)
        for k, v in heads:
            pp = doc.add_paragraph()
            pp.paragraph_format.left_indent = Cm(0.3 if k == "h1" else 0.8)
            rr = pp.add_run(v.replace("`", "")); set_font(rr, CN_FONT, 9.5,
                                                          bold=(k == "h1"),
                                                          color=RGBColor(0x37, 0x41, 0x51))
        doc.add_page_break()

    for kind, payload in blocks:
        if kind in ("h1", "h2", "h3"):
            level = {"h1": 1, "h2": 2, "h3": 3}[kind]
            h = doc.add_heading(level=level)
            r = h.add_run(payload.replace("`", ""))
            set_font(r, CN_FONT, {1: 16, 2: 13, 3: 11.5}[level], bold=True,
                     color=RGBColor(0x1F, 0x23, 0x28))
            if level == 1:
                h.paragraph_format.space_before = Pt(14)
            continue
        if kind == "p":
            p = doc.add_paragraph(); add_inline(p, payload); continue
        if kind == "quote":
            p = doc.add_paragraph()
            shade(p, "F3F4F6")
            p.paragraph_format.left_indent = Cm(0.4)
            add_inline(p, payload, size=10, color=RGBColor(0x37, 0x41, 0x51)); continue
        if kind in ("ul", "ol"):
            for item in payload:
                p = doc.add_paragraph(style="List Bullet" if kind == "ul" else "List Number")
                add_inline(p, item)
            continue
        if kind == "code":
            for ln in payload.splitlines() or [""]:
                p = doc.add_paragraph()
                shade(p, "F6F8FA")
                p.paragraph_format.left_indent = Cm(0.3)
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.15
                r = p.add_run(ln if ln else " ")
                set_font(r, MONO_FONT, 8.5)
            doc.add_paragraph()
            continue
        if kind == "table":
            if not payload:
                continue
            cols = max(len(r) for r in payload)
            t = doc.add_table(rows=len(payload), cols=cols)
            t.style = "Table Grid"
            t.alignment = WD_TABLE_ALIGNMENT.CENTER
            for ri, row in enumerate(payload):
                for ci in range(cols):
                    cell = t.cell(ri, ci)
                    cell.text = ""
                    pp = cell.paragraphs[0]
                    pp.paragraph_format.space_after = Pt(0)
                    add_inline(pp, row[ci] if ci < len(row) else "", size=9.5)
                    if ri == 0:
                        for r_ in pp.runs:
                            r_.bold = True
            doc.add_paragraph()
            continue
        if kind == "hr":
            doc.add_paragraph()
            continue

    doc.save(OUT)
    print(f"[docx] {OUT}  ({os.path.getsize(OUT)/1024:.0f} KB)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    build_doc()
