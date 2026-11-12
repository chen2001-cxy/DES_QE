"""把 docs/ 下的 Markdown 转成 Word（python-docx）。

只处理文档里用到的 Markdown 子集：标题、段落、表格、代码块、列表、引用、行内粗体/代码。

用法：
    python tools/md_to_docx.py --src docs/19-第一阶段实验报告.md --dst out.docx
默认：docs/19 → deliverables/stage1/第一阶段实验报告_重建版.docx
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.shared import Pt, Cm

ROOT = Path(__file__).resolve().parents[1]
INLINE = re.compile(r"(\*\*.+?\*\*|`[^`]+`)")


def set_east_asia(style_or_run, font_name: str = "宋体") -> None:
    rpr = style_or_run.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = rpr.makeelement(qn("w:rFonts"), {})
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), font_name)


def add_inline(paragraph, text: str) -> None:
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            run = paragraph.add_run(part[2:-2])
            run.bold = True
        elif part.startswith("`") and part.endswith("`") and len(part) > 2:
            run = paragraph.add_run(part[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(9)
        else:
            paragraph.add_run(part.replace("\\|", "|"))


def flush_table(doc, rows: list[list[str]]) -> None:
    if not rows:
        return
    header, body = rows[0], rows[1:]
    table = doc.add_table(rows=1, cols=len(header))
    table.style = "Table Grid"
    table.autofit = True
    for idx, cell in enumerate(table.rows[0].cells):
        cell.text = ""
        add_inline(cell.paragraphs[0], header[idx])
        for run in cell.paragraphs[0].runs:
            run.bold = True
    for row in body:
        cells = table.add_row().cells
        for idx, value in enumerate(row[: len(header)]):
            cells[idx].text = ""
            add_inline(cells[idx].paragraphs[0], value)
    doc.add_paragraph()


def convert(src: Path, dst: Path) -> None:
    text = src.read_text(encoding="utf-8")
    doc = Document()

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10.5)
    set_east_asia(normal)
    for style_name in ("Heading 1", "Heading 2", "Heading 3", "Title"):
        try:
            set_east_asia(doc.styles[style_name])
        except KeyError:
            pass

    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()

        if line.startswith("```"):
            i += 1
            code_lines = []
            while i < len(lines) and not lines[i].startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            for code in code_lines:
                p = doc.add_paragraph()
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.space_before = Pt(0)
                run = p.add_run(code)
                run.font.name = "Consolas"
                run.font.size = Pt(8.5)
            doc.add_paragraph()
            continue

        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                row = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in row):
                    rows.append(row)
                i += 1
            flush_table(doc, rows)
            continue

        if not line.strip():
            i += 1
            continue

        if line.startswith("# "):
            doc.add_heading(line[2:].strip(), level=0)
        elif line.startswith("## "):
            doc.add_heading(line[3:].strip(), level=1)
        elif line.startswith("### "):
            doc.add_heading(line[4:].strip(), level=2)
        elif line.startswith("---"):
            pass
        elif line.startswith(">"):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.5)
            add_inline(p, line.lstrip("> ").strip())
            for run in p.runs:
                run.italic = True
        elif re.match(r"^[-*] ", line):
            p = doc.add_paragraph(style="List Bullet")
            add_inline(p, line[2:].strip())
        elif re.match(r"^\d+\. ", line):
            p = doc.add_paragraph(style="List Number")
            add_inline(p, re.sub(r"^\d+\.\s*", "", line))
        else:
            p = doc.add_paragraph()
            add_inline(p, line.strip())
        i += 1

    dst.parent.mkdir(parents=True, exist_ok=True)
    doc.save(dst)
    print(f"{src.name} -> {dst}（{dst.stat().st_size / 1024:.1f} KB）")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="docs/19-第一阶段实验报告.md")
    parser.add_argument("--dst", default="deliverables/stage1/第一阶段实验报告_重建版.docx")
    args = parser.parse_args()
    convert(ROOT / args.src, ROOT / args.dst)


if __name__ == "__main__":
    main()
