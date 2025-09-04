#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analyze a QA turn. Prints Markdown to stdout for embedding back into Gradio.

Usage (called by app.py):
  python scripts/analyze_answer.py \
    --question "地球表面多少是水？" \
    --answer "地球表面约70%被水覆盖..." \
    --contexts "snippet1<SEP>snippet2<SEP>..."
"""
import argparse, re, math
from difflib import SequenceMatcher

def ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--question", required=True)
    ap.add_argument("--answer", required=True)
    ap.add_argument("--contexts", default="")
    args = ap.parse_args()

    q = args.question.strip()
    a = args.answer.strip()
    ctx_list = [c for c in args.contexts.split("<SEP>") if c.strip()]

    # 简单指标
    has_number = bool(re.search(r"\d", a))
    has_percent = bool(re.search(r"%|％|百分之", a))
    length = len(a)
    # 粗糙“贴合度”：答案与每个上下文的相似度最高值
    sim = 0.0
    for c in ctx_list[:3]:
        sim = max(sim, ratio(a, c))

    # 关键字覆盖（从问题里抽关键词：中英文词+数字）
    words = re.findall(r"[\u4e00-\u9fff]{1,}|[A-Za-z]{2,}|\d+%?", q)
    covered = [w for w in words if re.search(re.escape(w), a, flags=re.IGNORECASE)]

    md = []
    md.append("### 🔎 Answer Analysis")
    md.append(f"- **Question**: {q}")
    md.append(f"- **Answer length**: {length} chars")
    md.append(f"- **Has number**: {has_number}")
    md.append(f"- **Has percent**: {has_percent}")
    md.append(f"- **Max similarity to context (0~1)**: {sim:.3f}")
    md.append(f"- **Query keywords**: `{', '.join(words)}`")
    md.append(f"- **Covered in answer**: `{', '.join(covered)}`")
    if not has_number and re.search(r"多少|how much|percentage|percent", q, re.IGNORECASE):
        md.append("> ⚠️ 该问题可能需要**数值/比例**，但回答里没有检测到数字/百分号。")
    if sim < 0.25 and ctx_list:
        md.append("> ⚠️ 回答与检索到的上下文相似度偏低，建议检查检索或改用更强的生成模型。")
    print("\n".join(md))

if __name__ == "__main__":
    main()
