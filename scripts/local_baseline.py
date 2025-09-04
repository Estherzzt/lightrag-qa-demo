#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Local baseline retriever (no LLM). Supports:
- Indexing cleaned texts from data/processed/*.txt (preferred)
- Also indexing raw txt in data/*.txt
- CLI args: --use-processed/--no-processed, --glob, --model, --topk, --chunk-size, --overlap

Usage examples:
  python scripts/local_baseline.py
  python scripts/local_baseline.py --model distiluse-base-multilingual-cased-v2
  python scripts/local_baseline.py --no-processed --glob "data/*.txt" --topk 8
"""

import os, glob, re, argparse
from typing import List, Tuple
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss

# -------- defaults (可通过命令行覆盖) ----------
DEFAULT_RAW_GLOB = "data/*.txt"
DEFAULT_PROC_GLOB = "data/processed/*.txt"
DEFAULT_CHUNK_SIZE = 350
DEFAULT_CHUNK_OVERLAP = 80
DEFAULT_TOPK = 5
# 英文优先可用 MiniLM，多语种推荐 distiluse；需要更强可换 BAAI/bge-m3
DEFAULT_MODEL = "distiluse-base-multilingual-cased-v2"
# ---------------------------------------------

def read_all_text(files: List[str]) -> List[Tuple[str, str]]:
    pairs = []
    for f in files:
        try:
            with open(f, "r", encoding="utf-8", errors="ignore") as fh:
                txt = fh.read()
            pairs.append((os.path.basename(f), txt))
        except Exception as e:
            print(f"[WARN] 读取失败 {f}: {e}")
    return pairs

def chunk_text(text: str, size: int, overlap: int) -> List[str]:
    chunks = []
    i = 0
    n = len(text)
    while i < n:
        chunks.append(text[i:i+size])
        i += max(1, size - overlap)
    return chunks

def build_index(chunks: List[str], model_name: str):
    model = SentenceTransformer(model_name)
    embs = model.encode(chunks, convert_to_numpy=True, show_progress_bar=True, normalize_embeddings=True)
    d = embs.shape[1]
    index = faiss.IndexFlatIP(d)  # 内积 + 归一化 = 余弦相似度
    index.add(embs.astype(np.float32))
    return model, index

def search(query: str, model, index, top_k: int = 5) -> Tuple[List[int], List[float]]:
    q = model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
    D, I = index.search(q, top_k)
    return I[0].tolist(), D[0].tolist()

def highlight(snippet: str, query: str, width: int = 320) -> str:
    q = re.escape(query.strip())
    m = re.search(q, snippet, flags=re.IGNORECASE)
    if not m:
        return snippet[:width] + ("..." if len(snippet) > width else "")
    s = max(0, m.start() - 80)
    e = min(len(snippet), m.end() + 80)
    head = "..." if s > 0 else ""
    tail = "..." if e < len(snippet) else ""
    return f"{head}{snippet[s:e]}{tail}"

def assemble_chunks(files_pairs: List[Tuple[str, str]], size: int, overlap: int):
    chunks, meta = [], []
    for fname, txt in files_pairs:
        parts = chunk_text(txt, size, overlap)
        chunks.extend(parts)
        meta.extend([fname] * len(parts))
    return chunks, meta

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--use-processed", dest="use_processed", action="store_true", default=True,
                    help="优先使用 data/processed/*.txt")
    ap.add_argument("--no-processed", dest="use_processed", action="store_false",
                    help="只使用 data/*.txt，不读 processed")
    ap.add_argument("--raw-glob", default=DEFAULT_RAW_GLOB)
    ap.add_argument("--proc-glob", default=DEFAULT_PROC_GLOB)
    ap.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    ap.add_argument("--overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    ap.add_argument("--topk", type=int, default=DEFAULT_TOPK)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()

    # 发现文件
    files = []
    if args.use_processed:
        files += sorted(glob.glob(args.proc_glob))
    files += sorted(glob.glob(args.raw_glob))
    files = list(dict.fromkeys(files))  # 去重

    if not files:
        print(f"[ERROR] 未找到数据文件。检查：\n  processed: {args.proc_glob}\n  raw:       {args.raw_glob}")
        print("提示：可先运行 scripts/preprocess.py 生成 data/processed/*.txt")
        return

    print(f"[INFO] 发现 {len(files)} 个文件：", [os.path.basename(f) for f in files])

    # 读取 + 分块
    pairs = read_all_text(files)
    chunks, meta = assemble_chunks(pairs, args.chunk_size, args.overlap)
    print(f"[INFO] 完成分块：{len(chunks)} 段。正在建立向量索引（首次会下载模型 {args.model}）...")

    model, index = build_index(chunks, args.model)
    print("[OK] 向量索引就绪。现在可以提问了。输入空行可退出。")

    while True:
        try:
            query = input("\nQ> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[EXIT]")
            break
        if not query:
            print("[EXIT]")
            break

        idxs, scores = search(query, model, index, args.topk)
        print(f"\n[Top {args.topk} 相关片段]")
        for rank, (idx, score) in enumerate(zip(idxs, scores), 1):
            if idx < 0 or idx >= len(chunks): 
                continue
            snip = highlight(chunks[idx], query)
            print(f"{rank}. score={score:.3f} | file={meta[idx]}")
            print(snip)
            print("-" * 60)

        # Baseline“答案”：拼接前几段原文
        answer = "\n".join([chunks[i] for i in idxs if 0 <= i < len(chunks)][:3])
        print("\n[Baseline Answer]")
        print(answer[:1000] + ("..." if len(answer) > 1000 else ""))

if __name__ == "__main__":
    main()
