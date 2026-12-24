"""Small helpers: directories, pagination, snippet generation and highlighting."""
import math
from pathlib import Path

from markupsafe import Markup, escape

from src.preprocessing.stemmer import stem_token
from src.preprocessing.tokenizer import TOKEN_RE


def ensure_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def paginate(total, page, per_page):
    """Return pagination info for ``total`` items."""
    pages = max(1, math.ceil(total / per_page)) if per_page else 1
    page = min(max(1, int(page or 1)), pages)
    start = (page - 1) * per_page
    end = min(start + per_page, total)
    return {
        "page": page, "pages": pages, "per_page": per_page, "total": total,
        "start": start, "end": end,
        "has_prev": page > 1, "has_next": page < pages,
        "window": list(range(max(1, page - 2), min(pages, page + 2) + 1)),
    }


def highlight_snippet(text, terms, max_chars=300):
    """Build an HTML-safe snippet around the first query-term match with <mark> highlights."""
    text = " ".join(str(text or "").split())
    if not text:
        return Markup("")
    terms = {t for t in terms if t}

    def is_hit(word):
        word = word.lower()
        return word in terms or stem_token(word) in terms

    spans = [(m.start(), m.end()) for m in TOKEN_RE.finditer(text) if is_hit(m.group())]
    start = 0
    if spans and spans[0][0] > max_chars // 3:
        start = text.rfind(" ", 0, max(0, spans[0][0] - 80)) + 1
    end = min(len(text), start + max_chars)
    if end < len(text):
        cut = text.rfind(" ", start, end)
        end = cut if cut > start else end
    out, pos = [], start
    for s, e in spans:
        if e <= start or s >= end:
            continue
        s, e = max(s, start), min(e, end)
        out.append(str(escape(text[pos:s])))
        out.append("<mark>%s</mark>" % escape(text[s:e]))
        pos = e
    out.append(str(escape(text[pos:end])))
    html = "".join(out)
    if start > 0:
        html = "…" + html
    if end < len(text):
        html += "…"
    return Markup(html)
