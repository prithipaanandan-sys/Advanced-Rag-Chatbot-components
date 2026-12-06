"""Document loader and structure-aware chunker.

Key points (why the old chunker gave bad answers):
* The old version flattened ALL whitespace, so headings, numbered steps and
  bullets of the .md file were destroyed. Now newlines/indentation are kept.
* Markdown files are split by HEADINGS (one chunk = one topic) and every chunk
  starts with its heading path ("Section: 4. CMS enquiries > RFQ > Operator").
* A step list is never cut in the middle of a line. If a section is too big it
  is split on paragraph / line boundaries, and the retriever re-joins all the
  parts of a section (see rag.py), so no step is lost.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple
import re

from pypdf import PdfReader

# Bump this whenever chunking logic changes -> files are re-indexed automatically.
CHUNKER_VERSION = 3


@dataclass
class DocumentChunk:
    chunk_id: str
    text: str
    source: str
    page: int
    section: str = ""
    section_id: str = ""
    idx: int = 0
    topic: str = ""


_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")


def _clean_text(text: str) -> str:
    """Normalise whitespace but KEEP line breaks and list indentation."""
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    lines = [re.sub(r"(?<=\S)[ \t]+", " ", ln).rstrip() for ln in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def load_file_pages(file_path: str) -> List[Tuple[int, str]]:
    """Extract (page_number, text) pairs from PDF, TXT, MD, or CSV files."""
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext == ".pdf":
        reader = PdfReader(str(path))
        pages = []
        for idx, page in enumerate(reader.pages, start=1):
            cleaned = _clean_text(page.extract_text() or "")
            if cleaned:
                pages.append((idx, cleaned))
        return pages

    if ext in {".txt", ".md", ".csv"}:
        content = _clean_text(path.read_text(encoding="utf-8", errors="ignore"))
        return [(1, content)] if content else []

    raise ValueError(f"Unsupported file type: {ext}")


# --------------------------------------------------------------------------- #
# Section detection
# --------------------------------------------------------------------------- #
def _strip_md(title: str) -> str:
    return re.sub(r"[*_`]+", "", title).strip()

def _topic_from_path(path_str: str) -> str:
    """'KB > 6. Awards > 6.17 Rules and limits' -> 'Awards'"""
    parts = [p.strip() for p in path_str.split(">")]
    if len(parts) < 2:
        return ""
    return re.sub(r"^\d+(\.\d+)*\.?\s*", "", parts[1]).strip()

def _split_sections(text: str, detect_headings: bool) -> List[Tuple[str, str]]:
    """Return [(heading_path, body)] in document order. Empty bodies are dropped
    (their title is still part of the child's heading path)."""
    sections: List[Tuple[str, str]] = []
    stack: List[Tuple[int, str]] = []
    buf: List[str] = []
    in_fence = False

    def flush() -> None:
        body = "\n".join(buf).strip("\n")
        if body.strip():
            sections.append((" > ".join(t for _, t in stack), body))
        buf.clear()

    for line in text.split("\n"):
        if _FENCE_RE.match(line):
            in_fence = not in_fence
        m = _HEADING_RE.match(line) if (detect_headings and not in_fence) else None
        if m:
            flush()
            level, title = len(m.group(1)), _strip_md(m.group(2))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
        else:
            buf.append(line)
    flush()
    return sections


# --------------------------------------------------------------------------- #
# Packing a section into size-limited pieces
# --------------------------------------------------------------------------- #
Block = Tuple[str, str]  # (text, joiner placed BEFORE this block)


def _split_long_line(line: str, limit: int) -> List[str]:
    parts = re.split(r"(?<=[.!?;])\s+", line)
    out: List[str] = []
    cur = ""
    for p in parts:
        while len(p) > limit:  # absolute last resort: cut on spaces
            cut = p.rfind(" ", 0, limit)
            cut = cut if cut > limit // 2 else limit
            if cur:
                out.append(cur)
                cur = ""
            out.append(p[:cut].strip())
            p = p[cut:].strip()
        if cur and len(cur) + 1 + len(p) > limit:
            out.append(cur)
            cur = p
        else:
            cur = f"{cur} {p}".strip()
    if cur:
        out.append(cur)
    return out


def _to_blocks(body: str, limit: int) -> List[Block]:
    blocks: List[Block] = []
    for para in re.split(r"\n\s*\n", body):
        para = para.strip("\n")
        if not para.strip():
            continue
        if len(para) <= limit:
            blocks.append((para, "\n\n"))
            continue
        first = True
        for ln in para.split("\n"):
            if not ln.strip():
                continue
            pieces = [ln] if len(ln) <= limit else _split_long_line(ln, limit)
            for p in pieces:
                blocks.append((p, "\n\n" if first else "\n"))
                first = False
    return blocks


def _join(blocks: List[Block]) -> str:
    out = ""
    for i, (text, joiner) in enumerate(blocks):
        out += (joiner if i else "") + text
    return out


def _pack(blocks: List[Block], limit: int, overlap: int) -> List[str]:
    pieces: List[str] = []
    cur: List[Block] = []
    for blk in blocks:
        if cur and len(_join(cur + [blk])) > limit:
            pieces.append(_join(cur))
            carry: List[Block] = []
            total = 0
            for b in reversed(cur):  # small overlap made of whole blocks
                if total + len(b[0]) > overlap:
                    break
                carry.insert(0, b)
                total += len(b[0])
            cur = carry if (carry and len(_join(carry + [blk])) <= limit) else []
        cur.append(blk)
    if cur:
        pieces.append(_join(cur))
    return pieces


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 150) -> List[str]:
    """Split plain text into line/paragraph-aligned chunks."""
    if not text:
        return []
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    return _pack(_to_blocks(text, chunk_size), chunk_size, overlap)


def process_document(file_path: str, chunk_size: int = 1200, overlap: int = 150) -> List[DocumentChunk]:
    """Load a file and return structured DocumentChunk objects."""
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    path = Path(file_path)
    filename = path.name
    ext = path.suffix.lower()
    pages = load_file_pages(file_path)
    results: List[DocumentChunk] = []
    counter = 0

    for page_num, page_text in pages:
        if ext == ".csv":
            header, _, rest = page_text.partition("\n")
            sections = [(f"Columns: {header}", rest)] if rest.strip() else [("", header)]
        else:
            sections = _split_sections(page_text, detect_headings=(ext == ".md"))
            if not sections:
                sections = [("", page_text)]

        for s_idx, (path_str, body) in enumerate(sections):
            path_str = path_str[:220]
            prefix = f"Section: {path_str}\n" if path_str else ""
            limit = max(chunk_size - len(prefix), chunk_size // 2)
            pieces = _pack(_to_blocks(body, limit), limit, overlap)
            section_id = f"{filename}::p{page_num}::s{s_idx}"
            for part, piece in enumerate(pieces):
                results.append(
                    DocumentChunk(
                        chunk_id=f"{section_id}::c{part}",
                        text=prefix + piece,
                        source=filename,
                        page=page_num,
                        section=path_str,
                        section_id=section_id,
                        idx=counter,
                        topic=_topic_from_path(path_str),
                    )
                )
                counter += 1
    return results
