# app.py —— 本地 RAG（上传预处理 + 检索 + OpenAI→Ollama→Baseline 三段式回退 + 外部分析）
# 运行：python app.py

import os, glob, re, subprocess, sys, shutil
from typing import List, Tuple
import numpy as np
import gradio as gr
import json
import requests

# ---------- OpenAI（可选） ----------
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())
try:
    from openai import OpenAI
    _oai_client = OpenAI()
except Exception:
    _oai_client = None
_OAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# ---------- Ollama（可选，本地小模型） ----------
_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:0.5b")
_OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")

def _looks_chinese(s: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in s)

def _shorten_to_two_sentences(text: str) -> str:
    sents = re.split(r'(?<=[。！？.!?])\s+', text.strip())
    return " ".join(sents[:2]).strip()

def _keyword_score(text: str, query: str) -> int:
    qs = [w for w in re.findall(r"[\u4e00-\u9fff]+|[A-Za-z]{2,}|\d+%?", query.lower()) if w]
    t = text.lower()
    return sum(1 for w in qs if w in t)

def _compose_prompt(query: str, context_chunks: list[str]) -> tuple[str, str]:
    """返回 (system_prompt, user_prompt) ，带语言与格式约束"""
    context = "\n\n".join(context_chunks[:3]).strip()
    is_cn = _looks_chinese(query)
    target_lang = "中文" if is_cn else "English"
    insuff = "信息不足" if is_cn else "Insufficient information"

    system = (
        "You are a precise academic assistant.\n"
        "RULES:\n"
        f"1) Reply ONLY in {target_lang}.\n"
        "2) Use ONLY the provided context; do not fabricate.\n"
        f"3) If the context lacks the answer, reply exactly: {insuff}.\n"
        "4) Be concise: prefer a numeric/percentage if applicable, then at most one short sentence.\n"
        "5) Output ONLY the final answer (no preface, no labels)."
    )
    user = (
        ("请使用中文回答。\n" if is_cn else "Answer in English.\n")
        + f"Context:\n{context}\n\nQuestion: {query}\n\nFinal answer:"
    )
    return system, user

def llm_answer_openai(query: str, context_chunks: list[str]) -> str:
    """OpenAI 生成；无 Key / 报错则抛异常"""
    if _oai_client is None or not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OpenAI not available")
    system, user = _compose_prompt(query, context_chunks)
    resp = _oai_client.chat.completions.create(
        model=_OAI_MODEL,
        messages=[{"role":"system","content":system}, {"role":"user","content":user}],
        temperature=0,
        max_tokens=80,
    )
    return resp.choices[0].message.content.strip()

def llm_answer_ollama(query: str, context_chunks: list[str]) -> str:
    """Ollama 本地模型生成；本地服务未启动或出错则抛异常"""
    system, user = _compose_prompt(query, context_chunks)
    # 将 system + user 拼在一个 prompt（兼容 /api/generate）
    prompt = f"[SYSTEM]\n{system}\n\n[USER]\n{user}\n"
    url = f"{_OLLAMA_BASE}/api/generate"
    payload = {
        "model": _OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0,
            "num_ctx": 4096
        }
    }
    try:
        r = requests.post(url, json=payload, timeout=60)
    except Exception as e:
        raise RuntimeError(f"Ollama request failed: {e}")
    if r.status_code != 200:
        raise RuntimeError(f"Ollama HTTP {r.status_code}: {r.text[:200]}")
    data = r.json()
    text = data.get("response", "").strip()
    if not text:
        raise RuntimeError("Ollama returned empty response")
    return text

# ---------- FAISS + SBERT ----------
try:
    import faiss
except ImportError:
    import faiss  # noqa: F401

from sentence_transformers import SentenceTransformer
# -----------------------------------

# ---- 可调参数 ----
RAW_DIR = "data/raw"
PROC_DIR = "data/processed"
DATA_GLOB = "data/*.txt"
PROC_GLOB = "data/processed/*.txt"
MODEL_NAME = "distiluse-base-multilingual-cased-v2"
CHUNK_SIZE = 350
CHUNK_OVERLAP = 80
TOPK_DEFAULT = 5
# ------------------

# 全局索引
_EMB_MODEL = None
_FAISS_INDEX = None
_CHUNKS: List[str] = []
_CHUNK_META: List[str] = []   # 文件来源名

def _ensure_dirs():
    os.makedirs("data", exist_ok=True)
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(PROC_DIR, exist_ok=True)

def _read_files(pattern: str) -> List[Tuple[str, str]]:
    pairs = []
    for fp in sorted(glob.glob(pattern)):
        try:
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                pairs.append((os.path.basename(fp), f.read()))
        except Exception as e:
            print(f"[WARN] 读取失败 {fp}: {e}")
    return pairs

def _chunk_text(fname: str, text: str, size: int, overlap: int) -> List[Tuple[str, str]]:
    out, i, n = [], 0, len(text)
    while i < n:
        out.append((fname, text[i:i+size]))
        i += max(1, size - overlap)
    return out

def _build_index():
    global _EMB_MODEL, _FAISS_INDEX, _CHUNKS, _CHUNK_META
    pairs = _read_files(PROC_GLOB) + _read_files(DATA_GLOB)

    if not pairs:
        _EMB_MODEL = None
        _FAISS_INDEX = None
        _CHUNKS, _CHUNK_META = [], []
        return "❌ 未找到任何文本文件。请上传 PDF/DOCX/TXT 后点【Upload & Preprocess】，或把 .txt 放到 data/。"

    _CHUNKS, _CHUNK_META = [], []
    for fname, text in pairs:
        for fn, ck in _chunk_text(fname, text, CHUNK_SIZE, CHUNK_OVERLAP):
            _CHUNKS.append(ck)
            _CHUNK_META.append(fn)

    if _EMB_MODEL is None:
        _EMB_MODEL = SentenceTransformer(MODEL_NAME)

    embs = _EMB_MODEL.encode(_CHUNKS, convert_to_numpy=True, show_progress_bar=True, normalize_embeddings=True)
    index = faiss.IndexFlatIP(embs.shape[1])
    index.add(embs.astype(np.float32))
    _FAISS_INDEX = index
    return f"✅ 已建立索引：{len(_CHUNKS)} 个分块，来自 {len(pairs)} 个文件。"

def _highlight(snippet: str, query: str, width: int = 320) -> str:
    q = query.strip()
    if not q:
        return (snippet[:width] + "...") if len(snippet) > width else snippet
    m = re.search(re.escape(q), snippet, flags=re.IGNORECASE)
    if not m:
        return (snippet[:width] + "...") if len(snippet) > width else snippet
    s = max(0, m.start() - 80)
    e = min(len(snippet), m.end() + 80)
    head = "..." if s > 0 else ""
    tail = "..." if e < len(snippet) else ""
    span = snippet[m.start():m.end()]
    return f"{head}{snippet[s:m.start()]}**{span}**{snippet[m.end():e]}{tail}"

def run_analyzers(question: str, contexts: list[str], answer: str) -> str:
    ctx_arg = "<SEP>".join(contexts[:5])
    analyzers = [
        ["python", "scripts/analyze_answer.py",
         "--question", question, "--answer", answer, "--contexts", ctx_arg],
    ]
    outputs = []
    for cmd in analyzers:
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            out = (res.stdout or "").strip()
            err = (res.stderr or "").strip()
            if out: outputs.append(out)
            if err: outputs.append(f"**[stderr]**\n```\n{err}\n```")
        except Exception as e:
            outputs.append(f"调用分析器失败：`{' '.join(cmd)}`\n\n```\n{e}\n```")
    return "\n\n---\n\n".join(outputs) if outputs else "_(No analyzer output)_"

def ask(query: str, topk: int):
    if not query or not query.strip():
        return "请先在左侧输入问题。", "", ""
    if _FAISS_INDEX is None or _EMB_MODEL is None or not _CHUNKS:
        msg = _build_index()
        if _FAISS_INDEX is None:
            return f"{msg}\n\n请先上传并预处理，或点击【Rebuild Index】。", "", ""

    # 检索
    qvec = _EMB_MODEL.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
    D, I = _FAISS_INDEX.search(qvec, topk)
    idxs, scores = I[0].tolist(), D[0].tolist()

    # Top-K 展示 & 收集候选
    lines, chosen = [f"### Top {topk} 相关片段"], []
    for r, (i, sc) in enumerate(zip(idxs, scores), start=1):
        if i < 0: continue
        src, snip = _CHUNK_META[i], _highlight(_CHUNKS[i], query)
        lines.append(f"**{r}.** *(score={sc:.3f}, file={src})*  \n{snip}")
        chosen.append(_CHUNKS[i])
    sources_md = "\n\n".join(lines)

    # 轻量 rerank：按关键词覆盖度 + 偏好较短文本
    chosen.sort(key=lambda c: (_keyword_score(c, query), len(c) < 500), reverse=True)

    # 生成答案：OpenAI → Ollama → Baseline
    mode_note = ""
    try:
        answer = llm_answer_openai(query, chosen[:3])
        mode_note = "（OpenAI）"
    except Exception as e_openai:
        try:
            answer = llm_answer_ollama(query, chosen[:3])
            mode_note = "（Ollama）"
        except Exception as e_ollama:
            # 回退：仅保留含 query 的句子，避免噪声
            filtered, qlow = [], query.lower().strip()
            for c in chosen[:3]:
                sents = re.split(r'(?<=[。！？.!?])\s+', c)
                keep = [ln for ln in sents if qlow in ln.lower()]
                if keep: filtered.append(" ".join(keep))
            answer = "\n".join(filtered) if filtered else (chosen[0] if chosen else "")
            mode_note = f"（Baseline 回退：OpenAI={e_openai} | Ollama={e_ollama}）"

    # 末端兜底：最多两句
    answer = _shorten_to_two_sentences(answer)
    answer = f"[模式] {mode_note}\n\n{answer}"

    # 分析面板
    analysis = run_analyzers(query, chosen, answer)
    return sources_md, answer, analysis

def rebuild():
    return gr.update(value=_build_index())

def _run_preprocess(chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP) -> str:
    cmd = [
        sys.executable, "scripts/preprocess.py",
        "--raw-dir", RAW_DIR, "--out-dir", PROC_DIR,
        "--chunk-size", str(chunk_size), "--overlap", str(overlap),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        out, err = proc.stdout.strip(), proc.stderr.strip()
        msg = out + (f"\n[stderr]\n{err}" if err else "")
        return msg or "[info] 预处理完成。"
    except FileNotFoundError:
        return "❌ 未找到 scripts/preprocess.py，请确认文件存在。"
    except Exception as e:
        return f"❌ 预处理异常：{e}"

def handle_upload(files, chunk_size: int, overlap: int):
    _ensure_dirs()
    saved = []
    if files:
        for f in files:
            filename = os.path.basename(getattr(f, "name", "uploaded"))
            ext = os.path.splitext(filename)[1].lower()
            if ext not in [".pdf", ".docx", ".txt"]:
                continue
            dst = os.path.join(RAW_DIR, filename)
            try:
                shutil.copy(getattr(f, "name", f), dst)
                saved.append(dst)
            except Exception as e:
                print(f"[WARN] 保存失败 {filename}: {e}")
    if not saved:
        return "⚠️ 未保存任何文件（仅支持 PDF/DOCX/TXT）。", gr.update(value=""), gr.update(value=""), gr.update(value="")

    prep_log = _run_preprocess(chunk_size=chunk_size, overlap=overlap)
    idx_msg = _build_index()
    status = f"[upload] 保存：{len(saved)} 个 -> {RAW_DIR}\n\n[preprocess]\n{prep_log}\n\n[index]\n{idx_msg}"
    return status, gr.update(value="已预处理并重建索引，可在右侧提问。"), gr.update(value=""), gr.update(value="")

# ---------- Gradio UI ----------
def _ensure_dirs():
    os.makedirs("data", exist_ok=True)
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(PROC_DIR, exist_ok=True)

_ensure_dirs()
with gr.Blocks(title="Local Graph-RAG (OpenAI → Ollama → Baseline)") as demo:
    gr.Markdown("## 📚 本地 RAG Demo\n- 上传文件 → 预处理 → 建索引\n- 优先 OpenAI；无额度或无 Key 时使用 Ollama 本地模型；仍失败则回退“干净 baseline”\n- 自动调用外部分析脚本展示质量指标")
    with gr.Row():
        with gr.Column(scale=2):
            upload = gr.Files(label="上传 PDF / DOCX / TXT（可多选）", file_count="multiple",
                              file_types=[".pdf", ".docx", ".txt"])
            cs = gr.Slider(200, 800, value=CHUNK_SIZE, step=10, label="分块大小 (字符)")
            ov = gr.Slider(0, 300, value=CHUNK_OVERLAP, step=10, label="分块重叠 (字符)")
            up_btn = gr.Button("📥 Upload & Preprocess")
            query = gr.Textbox(label="你的问题（支持中文/英文）", placeholder="例如：地球表面多少是水？ / What percentage of Earth's surface is water?")
            topk = gr.Slider(1, 10, value=TOPK_DEFAULT, step=1, label="Top-K 片段数")
            ask_btn = gr.Button("回答")
            rebuild_btn = gr.Button("🔄 Rebuild Index（当你手动更新了 data/ 或 processed/）")
            status = gr.Textbox(label="状态 / 日志", value="尚未建立索引。请上传文件并预处理，或点击 Rebuild Index。", lines=10)
        with gr.Column(scale=3):
            answer = gr.Textbox(label="Answer（OpenAI / Ollama / 干净 baseline）", lines=10)
            analysis_md = gr.Markdown(label="Analysis（自动外部脚本输出）")
            sources = gr.Markdown(label="Sources（Top-K 相关片段）")

    up_btn.click(handle_upload, inputs=[upload, cs, ov], outputs=[status, sources, answer, analysis_md])
    ask_btn.click(ask, inputs=[query, topk], outputs=[sources, answer, analysis_md])
    rebuild_btn.click(rebuild, inputs=None, outputs=status)

if __name__ == "__main__":
    print(_build_index())
    demo.launch()
