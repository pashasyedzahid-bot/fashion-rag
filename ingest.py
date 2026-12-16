"""Extract, chunk, embed, and index the project's fashion PDFs."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import fitz
import lancedb
from llama_index.core.schema import TextNode
from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parent
PDF_DIRECTORIES = (PROJECT_ROOT / "data" / "pdfs", PROJECT_ROOT)
DATABASE_PATH = PROJECT_ROOT / "data" / "lancedb"
TABLE_NAME = "fashion_pdfs"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 600
CHUNK_OVERLAP = 100


def find_pdf_files() -> list[Path]:
    """Find PDFs in data/pdfs and at the project root, without duplicates."""
    pdfs: set[Path] = set()
    pdf_directory, project_root = PDF_DIRECTORIES
    if pdf_directory.is_dir():
        pdfs.update(path.resolve() for path in pdf_directory.rglob("*.pdf"))
    if project_root.is_dir():
        pdfs.update(path.resolve() for path in project_root.glob("*.pdf"))
    return sorted(pdfs, key=lambda path: path.as_posix().lower())


def extract_pages(pdf_path: Path) -> list[dict[str, Any]]:
    """Extract non-empty text from each page, retaining source and page number."""
    pages: list[dict[str, Any]] = []
    with fitz.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append(
                    {
                        "text": text,
                        "source": pdf_path.name,
                        "page": page_number,
                    }
                )
    return pages


def chunk_pages(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Split pages into overlapping character chunks with LlamaIndex metadata."""
    chunks: list[dict[str, Any]] = []
    for page in pages:
        text = page["text"]
        start = 0
        chunk_position = 0
        while start < len(text):
            end = min(start + CHUNK_SIZE, len(text))
            chunk_text = text[start:end]
            node = TextNode(
                text=chunk_text,
                metadata={"source": page["source"], "page": page["page"]},
            )
            chunks.append(
                {
                    "node": node,
                    "text": chunk_text,
                    "source": page["source"],
                    "page": page["page"],
                    "position": chunk_position,
                }
            )
            chunk_position += 1
            if end == len(text):
                break
            start = end - CHUNK_OVERLAP
    return chunks


def _chunk_id(pdf_path: Path, page: int, chunk_position: int) -> str:
    resolved_path = pdf_path.resolve()
    try:
        relative_path = resolved_path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        relative_path = resolved_path.as_posix()
    identity = f"{relative_path}:{page}:{chunk_position}".encode("utf-8")
    return hashlib.sha256(identity).hexdigest()


def build_index(pdf_paths: list[Path] | None = None) -> int:
    """Rebuild the local LanceDB table from all discovered PDFs."""
    files = pdf_paths if pdf_paths is not None else find_pdf_files()
    if not files:
        raise FileNotFoundError(
            "No PDFs found. Add fashion PDFs to data/pdfs or the project root."
        )

    chunks: list[dict[str, Any]] = []
    extracted_files: list[Path] = []
    for pdf_path in files:
        pages = extract_pages(pdf_path)
        if not pages:
            print(f"Warning: no extractable text found in {pdf_path.name}; skipping.")
            continue
        extracted_files.append(pdf_path)
        for chunk in chunk_pages(pages):
            chunk["pdf_path"] = pdf_path
            chunks.append(chunk)

    if not chunks:
        raise ValueError(
            "No searchable PDF text was extracted. Scanned PDFs need OCR before "
            "they can be indexed."
        )

    print(f"Embedding {len(chunks)} chunks from {len(extracted_files)} PDF(s)...")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    vectors = model.encode(
        [chunk["text"] for chunk in chunks],
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    rows = []
    for chunk, vector in zip(chunks, vectors):
        rows.append(
            {
                "id": _chunk_id(chunk["pdf_path"], chunk["page"], chunk["position"]),
                "vector": vector.tolist(),
                "text": chunk["text"],
                "source": chunk["source"],
                "page": chunk["page"],
            }
        )

    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    db = lancedb.connect(str(DATABASE_PATH))
    db.create_table(TABLE_NAME, data=rows, mode="overwrite")
    print(f"Indexed {len(rows)} chunks in {DATABASE_PATH}.")
    return len(rows)


def main() -> None:
    build_index()


if __name__ == "__main__":
    main()
