"""把 docs/ 下的 Markdown 转成 Word（python-docx）。

支持：标题、段落（合并软换行）、表格（表头跨页重复、行不拆分）、代码块、
引用、有序/无序列表（手动编号，避免跨章节连续）、
以及以 "min" 开头的公式行 → Word 原生公式对象（OMML）。

用法：
    python tools/md_to_docx.py --src <输入.md> --dst <输出.docx>
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "qes" / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()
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


def add_equation(doc, text: str) -> None:
    """把一个公式字符串写成 Word 原生公式对象（单个 run，Unicode 数学符号）。"""
    omath_para = OxmlElement("m:oMathPara")
    omath = OxmlElement("m:oMath")
    run = OxmlElement("m:r")
    rpr = OxmlElement("m:rPr")
    sty = OxmlElement("m:sty")
    sty.set(qn("m:val"), "p")
    rpr.append(sty)
    run.append(rpr)
    rfonts = OxmlElement("w:rFonts")
    rfonts.set(qn("w:ascii"), "Cambria Math")
    rfonts.set(qn("w:hAnsi"), "Cambria Math")
    run.append(rfonts)
    text_el = OxmlElement("m:t")
    text_el.text = text
    run.append(text_el)
    omath.append(run)
    omath_para.append(omath)
    doc.element.body.append(omath_para)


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

    for index, row in enumerate(table.rows):
        tr_pr = row._tr.get_or_add_trPr()
        tr_pr.append(OxmlElement("w:cantSplit"))
        if index == 0:
            tr_pr.append(OxmlElement("w:tblHeader"))
        for cell in row.cells:
            for para in cell.paragraphs:
                para.paragraph_format.keep_with_next = index < len(table.rows) - 1


def convert(src: Path, dst: Path) -> None:
    text = src.read_text(encoding="utf-8")
    doc = Document()

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(4)
    set_east_asia(normal)
    for style_name in ("Heading 1", "Heading 2", "Heading 3", "Title"):
        try:
            set_east_asia(doc.styles[style_name])
        except KeyError:
            pass

    lines = text.splitlines()
    buffer: list[str] = []

    def flush() -> None:
        if not buffer:
            return
        merged = "".join(part.strip() for part in buffer)
        p = doc.add_paragraph()
        add_inline(p, merged)
        if merged.startswith("注："):
            for run in p.runs:
                run.font.size = Pt(9)
            p.paragraph_format.space_after = Pt(2)
        buffer.clear()

    i = 0
    while i < len(lines):
        line = lines[i].rstrip()

        if line.startswith("```"):
            flush()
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
            flush()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                row = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in row):
                    rows.append(row)
                i += 1
            flush_table(doc, rows)
            continue

        if not line.strip():
            flush()
            i += 1
            continue

        if line.startswith("#"):
            flush()
            level = len(line) - len(line.lstrip("#"))
            title = line[level:].strip()
            heading = doc.add_heading(title, level=max(0, level - 1))
            # 避免标题自带分页/与后文强绑定，导致末节单独占一页。
            fmt = heading.paragraph_format
            fmt.keep_with_next = False
            fmt.keep_together = False
            fmt.page_break_before = False
            i += 1
            continue

        if line.strip() == "---":
            flush()
            i += 1
            continue

        if line.startswith(">"):
            flush()
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.5)
            add_inline(p, line.lstrip("> ").strip())
            for run in p.runs:
                run.italic = True
            i += 1
            continue

        if re.match(r"^[-*] ", line):
            flush()
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.5)
            p.paragraph_format.first_line_indent = Cm(-0.5)
            p.paragraph_format.space_after = Pt(2)
            add_inline(p, "• " + line[2:].strip())
            i += 1
            continue

        if re.match(r"^\d+\. ", line):
            flush()
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.5)
            p.paragraph_format.first_line_indent = Cm(-0.5)
            p.paragraph_format.space_after = Pt(2)
            add_inline(p, line)
            i += 1
            continue

        if line.startswith("**") and "：" in line:
            flush()
            p = doc.add_paragraph()
            add_inline(p, line)
            i += 1
            continue

        if line.startswith("min") and "∑" in line:
            flush()
            p = doc.add_paragraph()
            p.alignment = 1
            run = p.add_run(line)
            run.font.name = "Cambria Math"
            run.font.size = Pt(10.5)
            doc.add_paragraph()
            i += 1
            continue

        buffer.append(line)
        i += 1

    flush()
    dst.parent.mkdir(parents=True, exist_ok=True)
    doc.save(dst)
    print(f"{src.name} -> {dst}（{dst.stat().st_size / 1024:.1f} KB）")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--dst", required=True)
    args = parser.parse_args()
    convert(ROOT / args.src, ROOT / args.dst)


if __name__ == "__main__":
    main()
