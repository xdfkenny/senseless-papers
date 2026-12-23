"""Build paper/main.html (MathJax) and paper/main.pdf (Chrome headless) from main.md."""
from __future__ import annotations

import html
import os
import re
import subprocess
import sys
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.join(HERE, "..", "paper")
MD = os.path.join(PAPER, "main.md")
HTML_OUT = os.path.join(PAPER, "main.html")
PDF_OUT = os.path.join(PAPER, "main.pdf")
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

CSS = r"""
@page {
  size: A4;
  margin: 19mm 18mm 19mm 18mm;
  @bottom-center {
    content: counter(page);
    font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
    font-size: 8pt;
    color: #627d98;
  }
}
html { font-size: 10.4pt; }
body {
  font-family: Georgia, "Times New Roman", serif;
  color: #10202e;
  line-height: 1.48;
  margin: 0 auto;
  max-width: 178mm;
  text-align: justify;
  hyphens: auto;
  -webkit-hyphens: auto;
}
h1.title {
  font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
  font-size: 21pt;
  line-height: 1.22;
  font-weight: 700;
  color: #102a43;
  text-align: left;
  margin: 0 0 8px 0;
  letter-spacing: -0.2px;
  hyphens: manual;
  -webkit-hyphens: manual;
}
h1.title + p, h1.title + p + p {
  font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
  font-size: 9.3pt;
  color: #486581;
  text-align: left;
  margin: 2px 0;
}
h1.title + p { font-weight: 700; color: #243b53; margin-top: 4px; }
h1.title + p + p { font-style: italic; margin-bottom: 12px; }
h2 {
  font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
  font-size: 14.2pt;
  color: #102a43;
  margin: 20px 0 7px 0;
  padding-bottom: 3px;
  border-bottom: 1px solid #cbd6e2;
  page-break-after: avoid;
  text-align: left;
}
h3 {
  font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
  font-size: 11.4pt;
  color: #1f4e79;
  margin: 14px 0 4px 0;
  page-break-after: avoid;
  text-align: left;
}
p { margin: 0 0 7.5px 0; orphans: 2; widows: 2; }
strong { color: #0b1f33; }
em { }
a { color: #1a5fb4; text-decoration: none; overflow-wrap: anywhere; word-break: normal; }
code {
  font-family: "SF Mono", Menlo, Consolas, monospace;
  font-size: 8.5pt;
  background: #f0f4f8;
  padding: 1px 3px;
  border-radius: 3px;
}
hr { border: none; border-top: 1px solid #d9e2ec; margin: 14px 0; }
h2#resumen + p {
  background: #f4f8fb;
  border-left: 4px solid #2a6fb0;
  padding: 9px 13px;
  font-size: 9.7pt;
  line-height: 1.42;
  margin: 6px 0 8px 0;
}
blockquote {
  background: #f4f8fb;
  border-left: 4px solid #2a6fb0;
  margin: 10px 0;
  padding: 7px 12px;
  font-size: 9.6pt;
}
.table-block { margin: 6px 0 14px 0; page-break-inside: avoid; }
.table-block > p {
  font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
  font-size: 8.7pt;
  line-height: 1.34;
  color: #243b53;
  margin: 0 0 5px 0;
  text-align: justify;
  hyphens: auto;
}
.table-wrap { margin: 0; page-break-inside: avoid; }
table.data-table {
  width: 100%;
  border-collapse: collapse;
  font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
  font-size: 7.9pt;
  line-height: 1.25;
  margin: 0;
}
table.data-table th {
  background: #102a43;
  color: #ffffff;
  padding: 5px 3px;
  font-weight: 600;
  border: none;
  vertical-align: bottom;
}
table.data-table td {
  padding: 3.6px 2.5px;
  border-bottom: 1px solid #d9e2ec;
  vertical-align: top;
}
table.data-table.numeric td, table.data-table.numeric th { white-space: nowrap; }
table.data-table.numeric td:first-child { white-space: normal; }
table.data-table.compare { font-size: 7.7pt; line-height: 1.25; }
table.data-table.compare td, table.data-table.compare th { white-space: normal; }
table.data-table.compare td:first-child { width: 13%; }
table.data-table.compare td:nth-child(2) { width: 27%; }
table.data-table.compare td:nth-child(3) { width: 27%; }
table.data-table.compare td:nth-child(4) { width: 20%; }
table.data-table tbody tr:nth-child(even) td { background: #f5f8fc; }
table.data-table td:first-child, table.data-table th:first-child { text-align: left !important; }
figure {
  margin: 10px 0 13px 0;
  page-break-inside: avoid;
  text-align: center;
}
figure img { width: 100%; max-width: 100%; height: auto; display: block; margin: 0 auto; }
figcaption {
  font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
  font-size: 8.6pt;
  line-height: 1.34;
  color: #243b53;
  text-align: justify;
  margin-top: 5px;
  hyphens: auto;
}
.math-display {
  text-align: center;
  margin: 6px 0 8px 0;
  page-break-inside: avoid;
}
mjx-container { font-size: 102% !important; }
mjx-container[display="true"] { margin: 0.35em 0 !important; }
ul, ol { margin: 3px 0 7px 0; padding-left: 21px; }
li { margin-bottom: 3.5px; }
li > p { margin-bottom: 4px; }
h2#referencias ~ p {
  font-size: 8.5pt;
  line-height: 1.33;
  margin-bottom: 4.5px;
  padding-left: 13px;
  text-indent: -13px;
  text-align: left;
}
"""

MATH_BLOCK = "ZZZBLOCKMATH{:05d}ZZZ"
MATH_INLINE = "ZZZINLINEMATH{:05d}ZZZ"


def slugify(text):
    text = re.sub(r"<[^>]+>", "", text)
    text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    return text or "sec"


def inline_md(text):
    """Inline markdown on already math-extracted text (placeholders are alnum)."""
    text = html.escape(text, quote=False)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<em>\1</em>", text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r'<a href="\2">\1</a>', text)
    text = re.sub(r"(https?://[^\s<]+)", r'<a href="\1">\1</a>', text)
    return text


def restore_inline(text):
    def repl(m):
        return "$" + html.escape(m.group(1), quote=False) + "$"
    return re.sub(r"ZZZINLINEMATH(\d{5})ZZZ", lambda m: repl(m), text) if False else text


def render_blocks(md_text, math_map):
    # restore inline math only at the very end; block placeholders handled explicitly
    lines = md_text.split("\n")
    out = []
    i = 0
    n = len(lines)
    first_h1 = True

    def flush_paragraph(buf):
        if not buf:
            return ""
        text = " ".join(x.strip() for x in buf)
        # split around block math placeholders
        parts = re.split(r"(ZZZBLOCKMATH\d{5}ZZZ)", text)
        res = []
        for part in parts:
            if not part:
                continue
            m = re.fullmatch(r"ZZZBLOCKMATH(\d{5})ZZZ", part.strip())
            if m:
                res.append(("MATH", int(m.group(1))))
            else:
                res.append(("TEXT", part.strip()))
        html_parts = []
        for kind, val in res:
            if kind == "MATH":
                raw = math_map["block"][val]
                html_parts.append(f'<div class="math-display">$${html.escape(raw, quote=False)}$$</div>')
            else:
                html_parts.append(f"<p>{inline_md(val)}</p>")
        return "\n".join(html_parts)

    while i < n:
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue
        # headings
        if stripped.startswith("#"):
            m = re.match(r"^(#{1,4})\s+(.*)$", stripped)
            if m:
                level = len(m.group(1))
                content = m.group(2).strip()
                if level == 1 and first_h1:
                    html_content = inline_md(content)
                    out.append(f'<h1 class="title">{html_content}</h1>')
                    first_h1 = False
                else:
                    tag = f"h{min(level, 3)}"
                    html_content = inline_md(content)
                    anchor = slugify(content)
                    out.append(f'<{tag} id="{anchor}">{html_content}</{tag}>')
                i += 1
                continue
        # horizontal rule
        if stripped == "---":
            out.append("<hr/>")
            i += 1
            continue
        # figure
        if stripped.startswith("[[fig:") and stripped.endswith("]]"):
            inner = stripped[len("[[fig:"):-2]
            path, cap = inner.split("|", 1)
            out.append(f'<figure><img src="{html.escape(path.strip())}" alt=""/>'
                       f'<figcaption>{inline_md(cap.strip())}</figcaption></figure>')
            i += 1
            continue
        # table
        if "|" in stripped and i + 1 < n and re.match(r"^\|?[\s:|-]+\|?$", lines[i + 1].strip()) and "-" in lines[i + 1]:
            rows = []
            j = i
            while j < n and "|" in lines[j] and lines[j].strip():
                rows.append(lines[j].strip())
                j += 1
            header = [c.strip() for c in rows[0].strip("|").split("|")]
            sep = [c.strip() for c in rows[1].strip("|").split("|")]
            aligns = []
            for s in sep:
                if s.startswith(":") and s.endswith(":"):
                    aligns.append("center")
                elif s.endswith(":"):
                    aligns.append("right")
                else:
                    aligns.append("left")
            first_hdr = header[0].strip() if header else ""
            cls = "data-table numeric" if (first_hdr.startswith("Método") or first_hdr.startswith("Variante")) else "data-table"
            t = [f'<div class="table-wrap"><table class="{cls}"><thead><tr>']
            for k, c in enumerate(header):
                al = aligns[k] if k < len(aligns) else "left"
                t.append(f'<th style="text-align:{al}">{inline_md(c)}</th>')
            t.append("</tr></thead><tbody>")
            for r in rows[2:]:
                cells = [c.strip() for c in r.strip("|").split("|")]
                t.append("<tr>")
                for k, c in enumerate(cells):
                    al = aligns[k] if k < len(aligns) else "left"
                    t.append(f'<td style="text-align:{al}">{inline_md(c)}</td>')
                t.append("</tr>")
            t.append("</tbody></table></div>")
            table_html = "".join(t)
            if out and out[-1].startswith("<p><strong>Tabla"):
                caption = out.pop()
                out.append(f'<div class="table-block">{caption}{table_html}</div>')
            else:
                out.append(table_html)
            i = j
            continue
        # blockquote
        if stripped.startswith("> "):
            buf = []
            while i < n and lines[i].strip().startswith("> "):
                buf.append(lines[i].strip()[2:].strip())
                i += 1
            out.append(f"<blockquote><p>{inline_md(' '.join(buf))}</p></blockquote>")
            continue
        # lists (ordered / unordered), allowing indented continuation with math blocks
        lm = re.match(r"^(\d+)\.\s+(.*)$", line) or re.match(r"^([-*])\s+(.*)$", line)
        if lm:
            ordered = bool(re.match(r"^\d+\.\s+", line))
            start_num = int(re.match(r"^(\d+)\.", line).group(1)) if ordered else 1
            items = []
            cur = None
            j = i
            while j < n:
                ln = lines[j]
                st = ln.strip()
                if not st:
                    # blank line: continue only if next line is indented continuation
                    if j + 1 < n and lines[j + 1].startswith(" ") and lines[j + 1].strip():
                        j += 1
                        continue
                    break
                m_ord = re.match(r"^(\d+)\.\s+(.*)$", ln)
                m_bul = re.match(r"^[-*]\s+(.*)$", ln)
                if ordered and m_ord:
                    if cur is not None:
                        items.append(cur)
                    cur = [m_ord.group(2)]
                    j += 1
                    continue
                if (not ordered) and m_bul and not ln.startswith(" "):
                    if cur is not None:
                        items.append(cur)
                    cur = [m_bul.group(1)]
                    j += 1
                    continue
                if ln.startswith(" ") or (ln.strip().startswith("ZZZBLOCKMATH")):
                    cur.append(ln.strip())
                    j += 1
                    continue
                break
            if cur is not None:
                items.append(cur)
            tag = "ol" if ordered else "ul"
            start_attr = f' start="{start_num}"' if ordered and start_num != 1 else ""
            out.append(f"<{tag}{start_attr}>")
            for item in items:
                text = " ".join(item)
                parts = re.split(r"(ZZZBLOCKMATH\d{5}ZZZ)", text)
                rendered = []
                for part in parts:
                    if not part.strip():
                        continue
                    m = re.fullmatch(r"ZZZBLOCKMATH(\d{5})ZZZ", part.strip())
                    if m:
                        raw = math_map["block"][int(m.group(1))]
                        rendered.append(f'<div class="math-display">$${html.escape(raw, quote=False)}$$</div>')
                    else:
                        rendered.append(inline_md(part.strip()))
                out.append("<li>" + " ".join(rendered) + "</li>")
            out.append(f"</{tag}>")
            i = j
            continue
        # paragraph: collect until blank or a block starter
        buf = []
        j = i
        while j < n:
            st = lines[j].strip()
            if not st:
                break
            if j > i and (
                st == "---" or st.startswith("#") or st.startswith("[[fig:") or st.startswith("> ")
                or re.match(r"^\d+\.\s+", lines[j]) or re.match(r"^[-*]\s+", lines[j])
                or ("|" in st and j + 1 < n and re.match(r"^\|?[\s:|-]+\|?$", lines[j + 1].strip()) and "-" in lines[j + 1])
            ):
                break
            buf.append(lines[j])
            j += 1
        out.append(flush_paragraph(buf))
        i = j

    body = "\n".join(out)
    # restore inline math
    def repl_inline(m):
        raw = math_map["inline"][int(m.group(1))]
        return "$" + html.escape(raw, quote=False) + "$"
    body = re.sub(r"ZZZINLINEMATH(\d{5})ZZZ", repl_inline, body)
    return body


def main():
    text = open(MD, encoding="utf-8").read()

    # expand tables
    def table_repl(m):
        name = m.group(1).strip()
        p = os.path.join(PAPER, "tables", name + ".md")
        return "\n" + open(p, encoding="utf-8").read().strip() + "\n"
    text = re.sub(r"^\[\[table:([^\]]+)\]\]\s*$", table_repl, text, flags=re.M)

    # extract display math
    display = []
    def block_repl(m):
        display.append(m.group(1).strip())
        return "\n" + MATH_BLOCK.format(len(display) - 1) + "\n"
    text = re.sub(r"\$\$(.+?)\$\$", block_repl, text, flags=re.S)

    # extract inline math
    inline = []
    def inline_repl(m):
        inline.append(m.group(1))
        return MATH_INLINE.format(len(inline) - 1)
    text = re.sub(r"(?<!\$)\$(?!\$)([^$\n]+?)\$(?!\$)", inline_repl, text)

    math_map = {"block": display, "inline": inline}
    body = render_blocks(text, math_map)

    page = f"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8"/>
<title>MOSS real: arquitectura, modelos matemáticos y banco de pruebas reproducible para un agente híbrido clásico-cuántico</title>
<script>
window.MathJax = {{
  tex: {{ inlineMath: [['$','$']], displayMath: [['$$','$$']], tags: 'none' }},
  options: {{ enableMenu: false, skipHtmlTags: ['script','noscript','style','textarea','pre','code'] }},
  chtml: {{ scale: 1.0 }},
  startup: {{
    ready: () => {{
      MathJax.startup.defaultReady();
      MathJax.startup.promise.then(() => {{ window.__MJ_DONE__ = true; }});
    }}
  }}
}};
</script>
<script src="vendor/mathjax/tex-chtml-full.js"></script>
<style>{CSS}</style>
</head>
<body>
{body}
</body>
</html>
"""
    with open(HTML_OUT, "w", encoding="utf-8") as f:
        f.write(page)
    print("wrote", HTML_OUT, f"({len(page)} chars, {len(display)} display eqs, {len(inline)} inline eqs)")

    if "--no-pdf" not in sys.argv:
        url = "file://" + os.path.abspath(HTML_OUT).replace(" ", "%20")
        node_script = os.path.join(HERE, "print_pdf.mjs")
        proc = subprocess.run(["node", node_script, url, PDF_OUT], capture_output=True, text=True, timeout=240)
        print(proc.stdout.strip())
        if proc.returncode != 0:
            print(proc.stderr[-2000:])
            sys.exit(1)
        print("wrote", PDF_OUT, os.path.getsize(PDF_OUT), "bytes")


if __name__ == "__main__":
    main()
