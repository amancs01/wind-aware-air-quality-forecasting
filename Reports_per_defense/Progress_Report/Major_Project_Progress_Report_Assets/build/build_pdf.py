"""Build Major_Project_Progress_Report.pdf from the Markdown source.

Markdown -> HTML (python-markdown) -> PDF (headless Chrome, CSS paged media
for page numbers). Two passes: pass 1 resolves the page of every heading from
the PDF's internal links (PyMuPDF); pass 2 writes those numbers into the TOC.
"""
import html
import re
import subprocess
import sys
from pathlib import Path

import markdown
import pymupdf

HERE = Path(__file__).resolve().parent
REPORT = HERE.parents[1]
MD = REPORT / "Major_Project_Progress_Report.md"
PDF = REPORT / "Major_Project_Progress_Report.pdf"
TMP_HTML = REPORT / "Major_Project_Progress_Report_Assets" / "build" / "_report.html"
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"

CSS = r"""
@page { size: A4; margin: 22mm 20mm 20mm 22mm;
  @bottom-center { content: counter(page); font: 9pt Calibri, sans-serif; color: #555; }
  @top-right { content: "Major Project Progress Report"; font: 8pt Calibri, sans-serif; color: #888; } }
@page :first { @bottom-center { content: none; } @top-right { content: none; } }
html { font-family: Cambria, Georgia, serif; font-size: 10.5pt; line-height: 1.42; color: #1a1a1a; }
body { margin: 0; }
h1, h2, h3, .cover, th, figcaption, .tcap, .toc { font-family: Calibri, "Segoe UI", sans-serif; }
h1 { font-size: 19pt; color: #13365f; border-bottom: 1.5px solid #13365f; padding-bottom: 4pt;
     margin: 0 0 12pt 0; break-before: page; break-after: avoid; }
h2 { font-size: 13.5pt; color: #13365f; margin: 16pt 0 6pt; break-after: avoid; }
h3 { font-size: 11.5pt; margin: 12pt 0 4pt; break-after: avoid; }
p { margin: 0 0 7pt 0; text-align: justify; orphans: 3; widows: 3; }
ul, ol { margin: 0 0 7pt 0; padding-left: 20pt; } li { margin-bottom: 2pt; }
code { font-family: Consolas, monospace; font-size: 8.8pt; background: #f2f4f7; padding: 0 2pt; border-radius: 2px; }
blockquote { margin: 8pt 0; padding: 8pt 11pt; background: #f3f6fa; border-left: 3px solid #4f7fb5; }
blockquote p { margin: 0; }
table { border-collapse: collapse; width: 100%; margin: 4pt 0 12pt; font-size: 8.6pt; line-height: 1.3;
        break-inside: avoid; }
tr { break-inside: avoid; }
thead { display: table-header-group; }
th { background: #e8eef6; color: #13365f; text-align: left; font-weight: 700; padding: 3.5pt 5pt;
     border-top: 1px solid #9fb4cf; border-bottom: 1px solid #9fb4cf; }
td { padding: 3pt 5pt; border-bottom: 0.5px solid #d5dbe3; vertical-align: top; }
.tcap { font-size: 9.3pt; margin: 10pt 0 3pt; break-after: avoid; text-align: left; }
figure { margin: 10pt 0 14pt; text-align: center; break-inside: avoid; }
figure img { max-width: 100%; max-height: 118mm; }
figcaption { font-size: 8.8pt; color: #333; margin-top: 4pt; text-align: left; line-height: 1.3; }
hr { display: none; }
.cover { height: 245mm; display: flex; flex-direction: column; justify-content: space-between; }
.cover .inst { font-size: 12pt; color: #333; letter-spacing: .3pt; }
.cover .kind { font-size: 13pt; color: #4f7fb5; text-transform: uppercase; letter-spacing: 2pt; margin-top: 60mm; }
.cover .title { font-size: 26pt; color: #13365f; font-weight: 700; line-height: 1.15; margin-top: 6mm; }
.cover .rule { border-top: 2px solid #13365f; width: 40mm; margin: 8mm 0; }
.cover .meta { font-size: 10.5pt; color: #333; line-height: 1.6; }
.cover .note { font-size: 9.5pt; color: #7a4a00; background: #fff6e5; border: 1px solid #e6c27a; padding: 8pt 10pt; }
.toc h1 { break-before: page; }
.toc ol { list-style: none; padding: 0; margin: 0; }
.toc li { display: flex; align-items: baseline; margin: 0; padding: 1.6pt 0; font-size: 10pt; }
.toc li.l1 { font-weight: 700; margin-top: 5pt; color: #13365f; }
.toc li.l2 { padding-left: 16pt; font-size: 9.4pt; }
.toc li a { color: inherit; text-decoration: none; }
.toc li .dots { flex: 1; border-bottom: 1px dotted #999; margin: 0 4pt; transform: translateY(-3pt); }
.toc .lists { margin-top: 14pt; font-size: 9pt; color: #444; }
a { color: #1f5fa8; text-decoration: none; }
"""


def md_to_body(text):
    text = re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.S)          # YAML
    text = text[text.index("# About This Report"):]                    # cover is generated
    body = markdown.markdown(text, extensions=["tables", "toc", "attr_list", "sane_lists"],
                             extension_configs={"toc": {"slugify": slug}})
    # figures with captions
    body = re.sub(r'<p><img alt="([^"]*)" src="([^"]+)" ?/?></p>',
                  lambda m: f'<figure><img src="{m.group(2)}" alt=""><figcaption>{m.group(1)}</figcaption></figure>',
                  body)
    # table captions: paragraphs that start with a bold "Table X."
    body = re.sub(r"<p><strong>(Table [0-9AB]+\.[0-9]+\.)", r'<p class="tcap"><strong>\1', body)
    return body


def slug(value, sep):
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def headings(body):
    return [(int(l), i, re.sub("<[^>]+>", "", t)) for l, i, t in
            re.findall(r'<h([12]) id="([^"]+)">(.*?)</h\1>', body)]


def toc_html(heads, pages):
    items = []
    for lvl, hid, title in heads:
        pg = pages.get(hid, "")
        items.append(f'<li class="l{lvl}"><a href="#{hid}">{title}</a><span class="dots"></span>'
                     f'<a href="#{hid}">{pg}</a></li>')
    return ('<div class="toc"><h1 id="contents">Contents</h1><ol>' + "".join(items) + "</ol>"
            '<p class="lists">The report contains numbered figures (Figure 1.1 to Figure 9.1) and tables '
            "(Table 2.1 to Table B.1); each is captioned with its data source.</p></div>")


COVER = """
<div class="cover"><div>
<div class="inst">Tribhuvan University<br>Institute of Engineering, Thapathali Campus</div>
<div class="kind">Major Project Progress Report</div>
<div class="title">Wind-Aware Air Quality Forecasting Using Graph Neural Networks and Temporal Learning</div>
<div class="rule"></div>
<div class="meta">Kathmandu Valley PM2.5 forecasting at 1, 6, 12 and 24 hours<br>
Status as of local commit <code>c7cd121</code> (branch <code>feature/wind-dynamic-gat-gru</code>)<br>
Report date: 16 December 2026</div></div>
<div class="note"><b>Scope:</b> all results are development-validation results. The held-out test periods
T1 and T2 have not been accessed, inspected or scored. Proposed work is labelled as proposed.</div>
</div>"""


def render(body_html, out_pdf):
    doc = (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
           f"<title>Major Project Progress Report</title><style>{CSS}</style></head>"
           f"<body>{body_html}</body></html>")
    TMP_HTML.write_text(doc, encoding="utf-8")
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--allow-file-access-from-files", f"--print-to-pdf={out_pdf}",
                    TMP_HTML.resolve().as_uri()], check=True, capture_output=True, timeout=300)


def heading_pages(pdf_path, toc_pages_max=4):
    doc = pymupdf.open(pdf_path)
    pages = {}
    for pno in range(min(toc_pages_max + 1, doc.page_count)):
        for ln in doc[pno].get_links():
            if ln.get("kind") == pymupdf.LINK_NAMED or ln.get("nameddest"):
                name = ln.get("nameddest") or ln.get("name")
                if name and "page" in ln and ln["page"] >= 0:
                    pages[name] = ln["page"] + 1
            elif ln.get("kind") == pymupdf.LINK_GOTO:
                pass
    # Fallback via resolved named destinations
    if not pages:
        for name, dest in doc.resolve_names().items():
            pages[name] = dest["page"] + 1
    return pages, doc.page_count


def main():
    md = MD.read_text(encoding="utf-8")
    body = md_to_body(md)
    # rewrite relative asset paths to absolute file URIs for Chrome
    assets = (REPORT / "Major_Project_Progress_Report_Assets").resolve().as_uri()
    body = body.replace('src="Major_Project_Progress_Report_Assets/', f'src="{assets}/')
    heads = headings(body)
    placeholder = {h[1]: "00" for h in heads}
    render(COVER + toc_html(heads, placeholder) + body, PDF)
    pages, n1 = heading_pages(PDF)
    missing = [h[1] for h in heads if h[1] not in pages]
    if missing:
        print("WARNING: unresolved headings:", missing[:10])
    render(COVER + toc_html(heads, pages) + body, PDF)
    pages2, n2 = heading_pages(PDF)
    stable = all(pages.get(h[1]) == pages2.get(h[1]) for h in heads)
    print(f"pages pass1={n1} pass2={n2}; toc stable={stable}; headings={len(heads)}")


if __name__ == "__main__":
    main()
