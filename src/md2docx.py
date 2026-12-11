# -*- coding: utf-8 -*-
"""Конвертер markdown-пособия в docx (заголовки, списки, код, таблицы)."""
import os, re, sys
from docx import Document
from docx.shared import Pt

def convert(md_path, docx_path):
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(11)
    lines = open(md_path, encoding="utf-8").read().splitlines()
    i = 0
    in_code = False
    code_buf = []
    tbl_rows = []
    def flush_table():
        nonlocal tbl_rows
        rows = [r for r in tbl_rows if not re.match(r"^\s*\|?[\s\-|]+\|?\s*$", r)]
        if rows:
            cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
            t = doc.add_table(rows=len(cells), cols=len(cells[0]))
            t.style = "Light Grid Accent 1"
            for ri, row in enumerate(cells):
                for ci, val in enumerate(row[: len(cells[0])]):
                    t.rows[ri].cells[ci].text = val
        tbl_rows = []
    while i < len(lines):
        ln = lines[i]
        i += 1
        if ln.strip().startswith("```"):
            if in_code:
                par = doc.add_paragraph()
                run = par.add_run("\n".join(code_buf))
                run.font.name = "Consolas"; run.font.size = Pt(9)
                code_buf = []
            in_code = not in_code
            continue
        if in_code:
            code_buf.append(ln)
            continue
        if "|" in ln and ln.strip().startswith("|"):
            tbl_rows.append(ln)
            continue
        elif tbl_rows:
            flush_table()
        if not ln.strip():
            continue
        if ln.startswith("### "):
            doc.add_heading(ln[4:], level=3)
        elif ln.startswith("## "):
            doc.add_heading(ln[3:], level=2)
        elif ln.startswith("# "):
            doc.add_heading(ln[2:], level=1)
        elif ln.strip().startswith("- "):
            doc.add_paragraph(re.sub(r"\*\*", "", ln.strip()[2:]), style="List Bullet")
        elif ln.strip() == "---":
            continue
        else:
            doc.add_paragraph(re.sub(r"\*\*", "", ln))
    if tbl_rows:
        flush_table()
    doc.save(docx_path)
    print("OK:", docx_path)

if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2])
