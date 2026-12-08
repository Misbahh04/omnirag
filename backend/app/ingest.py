"""PDF -> page text -> overlapping chunks -> embeddings -> store."""

import re
from io import BytesIO

from pypdf import PdfReader

from . import llm
from .config import settings
from .store import store


def clean(text: str) -> str:
    text = text.replace("­", "")
    text = re.sub(r"-\n(\w)", r"\1", text)  # re-join hyphenated line breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split(text: str, size: int, overlap: int) -> list[str]:
    """Split on paragraph/sentence boundaries into ~size-character chunks."""
    parts = re.split(r"(?<=[.!?])\s+|\n\n", text)
    chunks: list[str] = []
    cur = ""
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if len(cur) + len(part) + 1 <= size:
            cur = f"{cur} {part}".strip()
            continue
        if cur:
            chunks.append(cur)
        tail = cur[-overlap:] if overlap and cur else ""
        tail = tail[tail.find(" ") + 1 :] if " " in tail else tail
        while len(part) > size:  # a single huge sentence
            chunks.append(part[:size])
            part = part[size - overlap :]
        cur = f"{tail} {part}".strip()
    if cur:
        chunks.append(cur)
    return chunks


def ingest_pdf(name: str, data: bytes) -> dict:
    reader = PdfReader(BytesIO(data))
    chunks: list[dict] = []
    for pno, page in enumerate(reader.pages, start=1):
        text = clean(page.extract_text() or "")
        for piece in split(text, settings.CHUNK_SIZE, settings.CHUNK_OVERLAP):
            if len(piece) > 40:
                chunks.append({"doc": name, "page": pno, "text": piece})
    if not chunks:
        raise ValueError(f"No text found in {name}. Is it a scanned PDF?")

    if any(d["name"] == name for d in store.documents()):
        store.remove_doc(name)
    (store.dir / "uploads" / name).write_bytes(data)
    emb = llm.embed([c["text"] for c in chunks])
    store.add(chunks, emb)
    return {"name": name, "pages": len(reader.pages), "chunks": len(chunks)}
