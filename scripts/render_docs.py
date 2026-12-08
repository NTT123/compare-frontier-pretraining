"""Render article.md into docs/index.html (the GitHub Pages article).

    python scripts/render_docs.py

Only the contents of <article>…</article> are replaced; the page's head, styles, footer and scripts stay as they are in
docs/index.html, as does the date line under the title. `[[…]]` lines in article.md are figure slots: the result plot
becomes the live chart (docs/chart.js), the graph from Anthropic's post becomes docs/figure1.js, and any other slot is
shown as a marked placeholder until it has a figure.
Needs markdown-it-py (pip install markdown-it-py).
"""
import html
import re
from pathlib import Path

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parent.parent
ARTICLE = ROOT / "article.md"
PAGE = ROOT / "docs" / "index.html"

ANTHROPIC_POST = "https://www.anthropic.com/research/measuring-capabilities-pacing-frontier"
CHART_CAPTION = (
    "Figure 2. Compression ratios of the 52 open-weight anchor models on the two held-out sets, with the fitted line "
    "and its 90% prediction band (top), and each model's leave-one-out error (bottom).")
ANTHROPIC_CAPTION = (
    "Figure 1. Pretraining loss over time at Anthropic and at OpenAI, redrawn from Figure 1 of Anthropic's post. "
    "Anthropic's caption: “Pretraining loss over time. The datasets "
    "and units differ, so heights are not comparable between OpenAI and Anthropic. The lowest-loss internal Anthropic "
    "model on this plot is our most capable internally deployed model. Note that we measured the losses for Claude 1, "
    "Claude 3 Opus, and Claude 3.7 Sonnet on a near-final checkpoint (not the one released). Claude models are dated "
    "at internal release, except for Claude 1 and Claude 2, which are dated at public release. Fable 5.1 is dated at "
    "an earlier internal version of that model.” "
    f'Source: <a href="{ANTHROPIC_POST}">{ANTHROPIC_POST}</a>')


def figure(element_id: str, caption: str) -> str:
    """A figure whose chart is drawn into the element by one of the page's scripts."""
    return f'<figure>\n  <div id="{element_id}"></div>\n  <figcaption>{caption}</figcaption>\n</figure>'


def slot(match: re.Match) -> str:
    """The figure for one `[[…]]` line of the article, or a marked placeholder if it has none yet."""
    note = match.group(1).strip()
    if "result plot" in note.lower():
        return figure("pilot-chart", CHART_CAPTION)
    if "anthropic" in note.lower():
        return figure("figure1", ANTHROPIC_CAPTION)
    return f'<p class="todo">{html.escape(note)}</p>'


def main() -> None:
    body = MarkdownIt("commonmark").render(ARTICLE.read_text())
    body = re.sub(r"<p>\[\[(.+?)\]\]</p>", slot, body)
    body = re.sub(r"<p>Summary:", '<p class="summary"><strong>Summary:</strong>', body)

    page = PAGE.read_text()
    date = re.search(r'<p class="date">.*?</p>', page, re.S)
    if date:
        body = body.replace("</h1>", "</h1>\n" + date.group(0), 1)
    title = re.search(r"<h1>(.*?)</h1>", body, re.S).group(1)
    page = re.sub(r"<title>.*?</title>", lambda _: f"<title>{title}</title>", page, count=1, flags=re.S)
    page, n = re.subn(r"<article>.*?</article>", lambda _: f"<article>\n{body}</article>", page, count=1, flags=re.S)
    if n != 1:
        raise SystemExit(f"{PAGE}: no <article>…</article> to fill")
    PAGE.write_text(page)
    print(f"wrote {PAGE.relative_to(ROOT)} from {ARTICLE.name}")


if __name__ == "__main__":
    main()
