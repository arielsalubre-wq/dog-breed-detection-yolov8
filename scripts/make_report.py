"""
Build the final project report in DOCX and PDF from one Markdown file.

Markdown subset supported: # headings, paragraphs, - bullets, 1. numbered
lists, | tables |, ``` code blocks ```, ![images](path), --- rules,
**bold** and `inline code`.

Usage:
    python scripts/make_report.py --md documentation/final_report.md
Outputs:
    documentation/final_report.docx
    documentation/final_report.pdf   (via headless Edge/Chrome)
"""

import argparse
import base64
import html
import re
import subprocess
from pathlib import Path

from docx import Document
from docx.shared import Inches, Pt, RGBColor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
]

CSS = """
@page { size: A4; margin: 18mm 16mm; }
body { font-family: 'Segoe UI', Arial, sans-serif; font-size: 10.5pt; color: #222; line-height: 1.5; }
h1 { font-size: 17pt; color: #123f6d; border-bottom: 2px solid #123f6d; padding-bottom: 4px; text-align: center; }
h2 { font-size: 13pt; color: #123f6d; margin-top: 22px; border-bottom: 1px solid #b8c7d8; padding-bottom: 2px; page-break-after: avoid; }
h3 { font-size: 11pt; color: #33475b; page-break-after: avoid; }
table { border-collapse: collapse; width: 100%; margin: 8px 0; font-size: 9.5pt; page-break-inside: avoid; }
th, td { border: 1px solid #9fb0c3; padding: 4px 7px; text-align: left; vertical-align: top; }
th { background: #e8eef5; }
code { background: #f0f2f4; padding: 1px 4px; border-radius: 3px; font-family: Consolas, monospace; font-size: 9pt; }
pre { background: #f5f6f8; border: 1px solid #d9dde2; padding: 8px 10px; border-radius: 4px; page-break-inside: avoid; }
img { max-width: 100%; margin: 8px 0; page-break-inside: avoid; }
hr { border: none; border-top: 1px solid #ccc; margin: 18px 0; }
"""


# ---------------------------------------------------------------- parsing
def parse_blocks(text):
    """Turn markdown into a list of (kind, payload) blocks."""
    blocks, lines, i = [], text.splitlines(), 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if stripped.startswith("```"):  # code block
            code_lines = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            blocks.append(("code", "\n".join(code_lines)))
        elif re.match(r"^(#{1,4})\s", stripped):  # heading
            level = len(stripped) - len(stripped.lstrip("#"))
            blocks.append((f"h{level}", stripped.lstrip("#").strip()))
        elif stripped.startswith("|"):  # table
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            blocks.append(("table", rows))
            continue
        elif re.match(r"^!\[.*\]\(.+\)$", stripped):  # image
            match = re.match(r"^!\[(.*?)\]\((.+?)\)$", stripped)
            blocks.append(("image", (match.group(1), match.group(2))))
        elif stripped.startswith("- "):
            items = []
            while i < len(lines) and lines[i].strip().startswith("- "):
                items.append(lines[i].strip()[2:])
                i += 1
            blocks.append(("bullets", items))
            continue
        elif re.match(r"^\d+\.\s", stripped):
            items = []
            while i < len(lines) and re.match(r"^\d+\.\s", lines[i].strip()):
                items.append(re.sub(r"^\d+\.\s", "", lines[i].strip()))
                i += 1
            blocks.append(("numbers", items))
            continue
        elif stripped == "---":
            blocks.append(("hr", None))
        elif stripped:
            blocks.append(("p", stripped))
        i += 1
    return blocks


INLINE = re.compile(r"(\*\*.+?\*\*|`.+?`)")


def inline_runs(text):
    """Split text into (part, style) where style is plain/bold/code."""
    parts = []
    for chunk in INLINE.split(text):
        if not chunk:
            continue
        if chunk.startswith("**") and chunk.endswith("**"):
            parts.append((chunk[2:-2], "bold"))
        elif chunk.startswith("`") and chunk.endswith("`"):
            parts.append((chunk[1:-1], "code"))
        else:
            parts.append((chunk, "plain"))
    return parts


# ---------------------------------------------------------------- DOCX
def build_docx(blocks, out_path: Path, base_dir: Path):
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)

    for kind, payload in blocks:
        if kind == "h1":
            doc.add_heading(payload, level=0)
        elif kind in ("h2", "h3", "h4"):
            doc.add_heading(payload, level=int(kind[1]) - 1)
        elif kind == "p":
            para = doc.add_paragraph()
            for part, style_name in inline_runs(payload):
                run = para.add_run(part)
                if style_name == "bold":
                    run.bold = True
                elif style_name == "code":
                    run.font.name = "Consolas"
                    run.font.size = Pt(9)
        elif kind in ("bullets", "numbers"):
            for item in payload:
                para = doc.add_paragraph(style="List Bullet" if kind == "bullets" else "List Number")
                for part, style_name in inline_runs(item):
                    run = para.add_run(part)
                    if style_name == "bold":
                        run.bold = True
                    elif style_name == "code":
                        run.font.name = "Consolas"
        elif kind == "table" and payload:
            table = doc.add_table(rows=len(payload), cols=len(payload[0]))
            table.style = "Table Grid"
            for r, row in enumerate(payload):
                for c, cell in enumerate(row[: len(payload[0])]):
                    cell_obj = table.cell(r, c)
                    cell_obj.text = cell
                    if r == 0:
                        for run in cell_obj.paragraphs[0].runs:
                            run.bold = True
        elif kind == "code":
            para = doc.add_paragraph()
            run = para.add_run(payload)
            run.font.name = "Consolas"
            run.font.size = Pt(8.5)
        elif kind == "image":
            alt, src = payload
            img = (base_dir / src).resolve()
            if img.exists():
                doc.add_picture(str(img), width=Inches(6.2))
                doc.add_paragraph(alt).italic = True
            else:
                doc.add_paragraph(f"[image pending: {src}]").italic = True
        elif kind == "hr":
            doc.add_paragraph("_" * 60)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_path)


# ---------------------------------------------------------------- PDF
def build_html(blocks, base_dir: Path) -> str:
    out = []
    for kind, payload in blocks:
        if kind in ("h1", "h2", "h3", "h4"):
            level = kind[1]
            out.append(f"<h{level}>{html.escape(payload)}</h{level}>")
        elif kind == "p":
            text = html.escape(payload)
            text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
            text = re.sub(r"`(.+?)`", r"<code>\1</code>", text)
            out.append(f"<p>{text}</p>")
        elif kind in ("bullets", "numbers"):
            tag = "ul" if kind == "bullets" else "ol"
            items = "".join(f"<li>{html.escape(i)}</li>" for i in payload)
            out.append(f"<{tag}>{items}</{tag}>")
        elif kind == "table" and payload:
            head = "".join(f"<th>{html.escape(c)}</th>" for c in payload[0])
            rows = "".join(
                "<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in row) + "</tr>"
                for row in payload[1:])
            out.append(f"<table><tr>{head}</tr>{rows}</table>")
        elif kind == "code":
            out.append(f"<pre><code>{html.escape(payload)}</code></pre>")
        elif kind == "image":
            alt, src = payload
            img = (base_dir / src).resolve()
            if img.exists():
                data = base64.b64encode(img.read_bytes()).decode()
                out.append(f'<img alt="{html.escape(alt)}" src="data:image/png;base64,{data}">')
            else:
                out.append(f"<p><i>[image pending: {html.escape(src)}]</i></p>")
        elif kind == "hr":
            out.append("<hr>")
    return f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{''.join(out)}</body></html>"


def build_pdf(html_text: str, out_path: Path):
    browser = next((b for b in BROWSERS if Path(b).exists()), None)
    if browser is None:
        print("No Edge/Chrome found - open the HTML and print it to PDF manually.")
        return False
    tmp_html = out_path.with_suffix(".html")
    tmp_html.write_text(html_text, encoding="utf-8")
    uri = tmp_html.resolve().as_uri()
    pdf_abs = out_path.resolve()
    subprocess.run([browser, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf_abs}", uri],
                   check=False, capture_output=True)
    return pdf_abs.exists()


def main():
    parser = argparse.ArgumentParser(description="Build the report in DOCX and PDF")
    parser.add_argument("--md", default="documentation/final_report.md")
    parser.add_argument("--docx", default="documentation/final_report.docx")
    parser.add_argument("--pdf", default="documentation/final_report.pdf")
    args = parser.parse_args()

    md_path = Path(args.md)
    if not md_path.exists():
        raise SystemExit(f"ERROR: {md_path} not found")
    blocks = parse_blocks(md_path.read_text(encoding="utf-8"))
    base_dir = md_path.parent

    docx_path = Path(args.docx)
    build_docx(blocks, docx_path, base_dir)
    print("DOCX written:", docx_path.resolve())

    html_text = build_html(blocks, base_dir)
    pdf_path = Path(args.pdf)
    if build_pdf(html_text, pdf_path):
        print("PDF written :", pdf_path.resolve())
    else:
        print("PDF failed - HTML saved next to the report for manual printing.")


if __name__ == "__main__":
    main()
