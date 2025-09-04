#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Preprocess documents for local RAG:
- Read PDF / DOCX / TXT from data/raw/
- Normalize, clean, and chunk into overlapping segments
- Write cleaned .txt to data/processed/<stem>.txt
- Write merged corpus to data/processed/corpus.txt

Usage:
  python scripts/preprocess.py
  python scripts/preprocess.py --chunk-size 400 --overlap 80
  python scripts/preprocess.py --raw-dir data/raw --out-dir data/processed
"""

import os
import re
import sys
import argparse
from pathlib import Path
from typing import Iterable, List

# Optional utils for better text normalization
try:
    from ftfy import fix_text
except Exception:
    def fix_text(x: str) -> str:  # fallback
        return x

try:
    from unidecode import unidecode
except Exception:
    def unidecode(x: str) -> str:  # fallback
        return x

# Readers
def read_txt(fp: Path) -> str:
    return fp.read_text(encoding="utf-8", errors="ignore")

def read_pdf(fp: Path) -> str:
    # using pypdf (lightweight)
    try:
        from pypdf import PdfReader
    except Exception as e:
        raise RuntimeError(
            "Missing dependency 'pypdf'. Install with: pip install pypdf"
        ) from e
    reader = PdfReader(str(fp))
    pages = []
    for i, page in enumerate(reader.pages):
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            pages.append("")
    return "\n\n".join(pages)

def read_docx(fp: Path) -> str:
    try:
        import docx  # python-docx
    except Exception as e:
        raise RuntimeError(
            "Missing dependency 'python-docx'. Install with: pip install python-docx"
        ) from e
    doc = docx.Document(str(fp))
    return "\n".join([p.text for p in doc.paragraphs])


# Cleaning & chunking
def basic_clean(text: str) -> str:
    # normalize unicode glitches & narrow to printable
    text = fix_text(text)
    # Keep original CJK; don't unidecode if it’s mainly CJK
    # Heuristic: if latin ratio high, unidecode; else keep
    sample = text[:2000]
    latin = sum(ch.isascii() for ch in sample)
    if latin / max(1, len(sample)) > 0.7:
        text = unidecode(text)

    # Normalize line breaks and whitespace
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse too many newlines, but keep paragraph breaks
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Collapse spaces in lines
    text = re.sub(r"[ \t]{2,}", " ", text)

    # Remove common boilerplate artifacts
    text = re.sub(r"\f", "\n", text)  # form feed from PDFs
    return text.strip()


def split_into_sentences(text: str) -> List[str]:
    """
    A simple, multilingual-friendly sentence splitter.
    - Splits on ., !, ?, or Chinese 。！？ with some heuristics
    """
    # Normalize Chinese punctuation spacing
    text = re.sub(r"([。！？])", r"\1\n", text)
    # Also break on western sentence end
    text = re.sub(r"([.!?])\s+", r"\1\n", text)
    # Split lines; keep non-empty
    sents = [s.strip() for s in text.split("\n") if s.strip()]
    return sents


def chunk_sentences(sents: List[str], chunk_size: int = 350, overlap: int = 80) -> List[str]:
    """
    Assemble chunks by approx character count with overlap.
    """
    chunks: List[str] = []
    buf: List[str] = []
    cur_len = 0

    for s in sents:
        slen = len(s)
        if cur_len + slen + 1 <= chunk_size:
            buf.append(s)
            cur_len += slen + 1
        else:
            if buf:
                chunks.append(" ".join(buf).strip())
            # start new buffer. Add overlap from end of previous chunk
            if overlap > 0 and chunks:
                tail = chunks[-1][-overlap:]
                # try to align overlap to sentence boundary (best-effort)
                buf = [tail + " " + s]
                cur_len = len(buf[0])
            else:
                buf = [s]
                cur_len = slen
    if buf:
        chunks.append(" ".join(buf).strip())

    # Final tidy
    chunks = [re.sub(r"\s{2,}", " ", c).strip() for c in chunks if c.strip()]
    return chunks


# I/O helpers
def write_text(fp: Path, text: str) -> None:
    fp.parent.mkdir(parents=True, exist_ok=True)
    fp.write_text(text, encoding="utf-8")


def preprocess_file(src: Path, out_dir: Path, chunk_size: int, overlap: int) -> List[str]:
    ext = src.suffix.lower()
    if ext == ".txt":
        raw = read_txt(src)
    elif ext == ".pdf":
        raw = read_pdf(src)
    elif ext in (".docx",):
        raw = read_docx(src)
    else:
        print(f"[skip] Unsupported type: {src.name}")
        return []

    cleaned = basic_clean(raw)
    sents = split_into_sentences(cleaned)
    chunks = chunk_sentences(sents, chunk_size=chunk_size, overlap=overlap)

    # Save cleaned full text
    out_txt = out_dir / f"{src.stem}.txt"
    write_text(out_txt, cleaned)

    # Optionally also save chunks per file
    out_chunks = out_dir / f"{src.stem}.chunks.txt"
    write_text(out_chunks, "\n\n".join(chunks))

    print(f"[ok] {src.name}: {len(cleaned):,} chars -> {len(chunks)} chunks")
    return chunks


def discover_inputs(raw_dir: Path) -> Iterable[Path]:
    exts = (".txt", ".pdf", ".docx")
    for p in sorted(raw_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in exts:
            yield p


def main():
    parser = argparse.ArgumentParser(description="Preprocess documents for local RAG")
    parser.add_argument("--raw-dir", type=str, default="data/raw", help="Input directory containing raw files")
    parser.add_argument("--out-dir", type=str, default="data/processed", help="Output directory for processed text")
    parser.add_argument("--chunk-size", type=int, default=350, help="Approx characters per chunk")
    parser.add_argument("--overlap", type=int, default=80, help="Character overlap between chunks")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not raw_dir.exists():
        print(f"[hint] Input dir not found: {raw_dir}. Creating it for you…")
        raw_dir.mkdir(parents=True, exist_ok=True)
        print("      Put your PDF/DOCX/TXT files into this folder and re-run.")
        sys.exit(0)

    all_chunks: List[str] = []
    files = list(discover_inputs(raw_dir))
    if not files:
        print(f"[warn] No input files found in {raw_dir}. Add some and re-run.")
        sys.exit(0)

    print(f"[info] Found {len(files)} files in {raw_dir}")
    for fp in files:
        try:
            chunks = preprocess_file(fp, out_dir, args.chunk_size, args.overlap)
            all_chunks.extend(chunks)
        except Exception as e:
            print(f"[error] Failed on {fp.name}: {e}")

    # Write merged corpus
    corpus_fp = out_dir / "corpus.txt"
    write_text(corpus_fp, "\n\n".join(all_chunks))
    print(f"[done] Wrote merged corpus with {len(all_chunks)} chunks -> {corpus_fp}")


if __name__ == "__main__":
    main()
