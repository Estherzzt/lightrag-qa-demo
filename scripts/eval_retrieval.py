#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluate retrieval quality with simple Top-k accuracy metrics.

Usage:
  python scripts/eval_retrieval.py
  python scripts/eval_retrieval.py --topk 5 --model distiluse-base-multilingual-cased-v2
"""

import os, glob, argparse, re
from typing import List, Tuple
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss

# -------- default settings ----------
DEFAULT_RAW_GLOB = "data/*.txt"
DEFAULT_PROC_GLOB = "data/processed/*.txt"
DEFAULT_MODEL = "distiluse-base-multilingual-cased-v2"
# -----------------------------------

# === small evaluation set (你可以自己扩充) ===
EVAL_SET = [
    ("地球表面多少是水？", ["70%", "水覆盖", "70 percent"]),
    ("水的沸点是多少？", ["100", "摄氏", "degrees"]),
    ("长城有多长？", ["2万", "20,000", "公里", "kilometer"]),
    ("What gases make up the Earth's atmosphere?", ["nitrogen", "oxygen", "氮气", "氧气"]),
]

def read_all_text(files: List[str]) -> List[Tuple[str, str]]:
    pairs = []
    for f in files:
        try:
            with open(f, "r", encoding="utf-8", errors="ignore") as fh:
                txt = fh.read()
            pairs.append((os.path.basename(f), txt))
        except Exception as e:
            print(f"[WARN] Failed to read {f}: {e}")
    return pairs

def chunk_text(text: str, size: int = 350, overlap: int = 80) -> List[str]:
    chunks = []
    i = 0
    n = len(text)
    while i < n:
        chunks.append(text[i:i+size])
        i += max(1, size - overlap)
    return chunks

def build_index(chunks: List[str], model_name: str):
    model = SentenceTransformer(model_name)
    embs = model.encode(chunks, convert_to_numpy=True, show_progress_bar=False, normalize_embeddings=True)
    d = embs.shape[1]
    index = faiss.IndexFlatIP(d)  # cosine sim (inner product + normed vectors)
    index.add(embs.astype(np.float32))
    return model, index

def search(query: str, model, index, chunks: List[str], top_k: int) -> List[str]:
    q = model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
    D, I = index.search(q, top_k)
    idxs = I[0].tolist()
    return [chunks[i] for i in idxs if i >= 0]

def evaluate(eval_set, model, index, chunks, topk_list=[1,3,5]):
    results = {k:0 for k in topk_list}
    total = len(eval_set)
    print(f"\n[INFO] Evaluating {total} queries...")

    for q, keywords in eval_set:
        retrieved = {k: search(q, model, index, chunks, top_k=k) for k in topk_list}

        for k in topk_list:
            # 判断是否命中：只要任一关键词出现在任一检索片段中
            hit = False
            for text in retrieved[k]:
                for kw in keywords:
                    if re.search(re.escape(kw), text, flags=re.IGNORECASE):
                        hit = True
                        break
                if hit: break
            if hit:
                results[k] += 1

    print("\n=== Retrieval Evaluation Results ===")
    for k in topk_list:
        acc = results[k] / total * 100
        print(f"Top-{k} Accuracy: {results[k]}/{total} = {acc:.1f}%")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-glob", default=DEFAULT_RAW_GLOB)
    ap.add_argument("--proc-glob", default=DEFAULT_PROC_GLOB)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--chunk-size", type=int, default=350)
    ap.add_argument("--overlap", type=int, default=80)
    ap.add_argument("--topk", type=int, nargs="+", default=[1,3,5])
    args = ap.parse_args()

    # 优先读 processed，再补 raw
    files = sorted(glob.glob(args.proc_glob)) + sorted(glob.glob(args.raw_glob))
    files = list(dict.fromkeys(files))  # 去重
    if not files:
        print("[ERROR] No data found. Put .txt into data/ or run preprocess first.")
        return

    pairs = read_all_text(files)
    chunks = []
    for fname, txt in pairs:
        chunks.extend(chunk_text(txt, args.chunk_size, args.overlap))

    print(f"[INFO] Loaded {len(chunks)} chunks from {len(files)} files.")
    model, index = build_index(chunks, args.model)

    evaluate(EVAL_SET, model, index, chunks, args.topk)

if __name__ == "__main__":
    main()
