#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RAG evaluation: retrieval (SBERT+FAISS) + OpenAI generation, keyword-based scoring.

Usage:
  python scripts/rag_eval.py
  python scripts/rag_eval.py --topk 3 --model distiluse-base-multilingual-cased-v2
"""

import os, re, glob, argparse, time
from typing import List, Tuple, Dict
import numpy as np

from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer
import faiss

# ---------- Defaults ----------
DEFAULT_RAW_GLOB = "data/*.txt"
DEFAULT_PROC_GLOB = "data/processed/*.txt"
DEFAULT_EMB_MODEL = "distiluse-base-multilingual-cased-v2"
DEFAULT_TOPK = 3
DEFAULT_OAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
# -----------------------------

# Small eval set (feel free to extend)
EVAL_SET = [
    ("地球表面多少是水？", ["70%", "70 percent", "70％", "七成"]),
    ("水的沸点是多少？", ["100", "100°C", "100 °C", "摄氏", "Celsius"]),
    ("长城有多长？", ["20000", "20,000", "两万", "2万"]),
    ("What gases make up the Earth's atmosphere?", ["nitrogen", "oxygen", "氮气", "氧气"]),
]

def read_all_text(files: List[str]) -> List[Tuple[str, str]]:
    pairs = []
    for f in files:
        try:
            with open(f, "r", encoding="utf-8", errors="ignore") as fh:
                pairs.append((os.path.basename(f), fh.read()))
        except Exception as e:
            print(f"[WARN] Failed to read {f}: {e}")
    return pairs

def chunk_text(text: str, size: int = 350, overlap: int = 80) -> List[str]:
    chunks, i, n = [], 0, len(text)
    while i < n:
        chunks.append(text[i:i+size])
        i += max(1, size - overlap)
    return chunks

def build_index(chunks: List[str], emb_model: str):
    model = SentenceTransformer(emb_model)
    embs = model.encode(chunks, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    d = embs.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(embs.astype(np.float32))
    return model, index

def retrieve(query: str, model, index, chunks: List[str], topk: int) -> List[str]:
    q = model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
    D, I = index.search(q, topk)
    idxs = [i for i in I[0].tolist() if i >= 0]
    return [chunks[i] for i in idxs]

def call_openai(context_chunks: List[str], query: str, model_name: str) -> str:
    load_dotenv()
    client = OpenAI()
    context = "\n\n".join(context_chunks[:3])
    sys_prompt = (
        "You are a precise academic assistant. Answer ONLY using the provided context. "
        "Return a concise final answer in the first line; optionally add one short supporting sentence."
    )
    msgs = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer in the query's language."}
    ]
    resp = client.chat.completions.create(
        model=model_name,
        messages=msgs,
        temperature=0,
    )
    return resp.choices[0].message.content.strip()

def contains_any(text: str, keywords: List[str]) -> bool:
    t = text.lower()
    for kw in keywords:
        if re.search(re.escape(kw.lower()), t):
            return True
    return False

def evaluate(eval_set, retr_model, retr_index, chunks, topk: int, oai_model: str):
    total = len(eval_set)
    correct = 0
    rows: List[Dict] = []
    for i, (q, kws) in enumerate(eval_set, 1):
        ctx = retrieve(q, retr_model, retr_index, chunks, topk)
        try:
            ans = call_openai(ctx, q, oai_model)
        except Exception as e:
            ans = f"[OpenAI error] {e}"
        ok = contains_any(ans, kws)
        correct += int(ok)
        rows.append({"Q": q, "Answer": ans, "Hit": ok, "Keywords": ", ".join(kws)})
        # 轻微节流，避免并发限流；也方便你观察日志
        time.sleep(0.2)

    acc = correct / total * 100
    print("\n=== RAG Generation Evaluation ===")
    print(f"Top-{topk} Context | Model={oai_model} | Score: {correct}/{total} = {acc:.1f}%")
    print("-" * 80)
    for r in rows:
        print(f"Q: {r['Q']}\nHit: {r['Hit']} | Keywords: {r['Keywords']}\nA: {r['Answer']}\n" + "-"*80)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-glob", default=DEFAULT_RAW_GLOB)
    ap.add_argument("--proc-glob", default=DEFAULT_PROC_GLOB)
    ap.add_argument("--emb-model", default=DEFAULT_EMB_MODEL, help="embedding model for retrieval")
    ap.add_argument("--oai-model", default=DEFAULT_OAI_MODEL, help="OpenAI chat model")
    ap.add_argument("--chunk-size", type=int, default=350)
    ap.add_argument("--overlap", type=int, default=80)
    ap.add_argument("--topk", type=int, default=DEFAULT_TOPK)
    args = ap.parse_args()

    files = sorted(glob.glob(args.proc_glob)) + sorted(glob.glob(args.raw_glob))
    files = list(dict.fromkeys(files))
    if not files:
        print("[ERROR] No data found. Put .txt into data/ or run preprocess first.")
        return

    pairs = read_all_text(files)
    all_chunks: List[str] = []
    for _, txt in pairs:
        all_chunks.extend(chunk_text(txt, args.chunk_size, args.overlap))

    print(f"[INFO] Loaded {len(all_chunks)} chunks from {len(files)} file(s). Building index with {args.emb_model}...")
    retr_model, retr_index = build_index(all_chunks, args.emb_model)

    # Sanity check for API key
    if not os.getenv("OPENAI_API_KEY"):
        print("[ERROR] OPENAI_API_KEY not found. Set it in .env or environment.")
        return

    evaluate(EVAL_SET, retr_model, retr_index, all_chunks, args.topk, args.oai_model)

if __name__ == "__main__":
    main()
