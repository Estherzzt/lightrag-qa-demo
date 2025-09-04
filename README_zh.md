# 📚 Academic RAG Assistant (LightRAG + Local Baseline)

**语言版本**: [English](README.md) | 中文  

一个基于 **LightRAG** 与 **FAISS 本地向量检索** 的轻量级 RAG 系统 Demo。  
支持中文问答，带有 **Gradio 网页界面**，无需任何 API Key。  

---

## ✨ 功能特点
- 🔍 多级检索生成：
  - 本地向量检索：`sentence-transformers` + `faiss`
  - OpenAI 生成（可选）：支持配置 API Key 开启增强功能
  - Ollama 本地模型（可选）：支持配置本地小模型作为备选
  - 基础检索：无需任何 API 的 Baseline 模式
- 🌐 完整 Gradio 界面：
  - 文件上传与预处理：支持 PDF、DOCX、TXT
  - 实时问答：检索相关片段 + 生成回答
  - 自动分析：关键词覆盖、答案质量评估
- 📊 评估工具集：
  - 检索质量评估：Top-K 准确率
  - RAG 系统评估：端到端问答评测
  - 答案分析：长度、数值、相似度等指标
- 📝 灵活数据管理：
  - 支持多种格式：PDF、DOCX、TXT
  - 自动预处理：清理、分段、建索引
  - 分级存储：raw → processed → corpus
- 🌍 中英双语支持：
  - 智能语言检测
  - 上下文相关答案
  - 双语评估集

---

## 🚀 快速开始

### 1. 克隆仓库
```bash
git clone https://github.com/Estherzzt/lightrag-qa-demo.git
cd lightrag-qa-demo
```

### 2. 创建环境 & 安装依赖
推荐使用 [Miniforge](https://github.com/conda-forge/miniforge)：
```bash
conda create -n lightrag python=3.10 -y
conda activate lightrag
pip install -r requirements.txt
```

### 3. 准备数据
```text
一些数据
```

### 4. 可选配置
```bash
# OpenAI 配置（可选）
export OPENAI_API_KEY=your_key_here
export OPENAI_MODEL=gpt-4     # 默认：gpt-4o-mini

# Ollama 配置（可选）
# 1. 安装 Ollama
brew install ollama    # macOS
# curl https://ollama.ai/install.sh | sh   # Linux

# 2. 拉取并运行模型（选择一个即可）
ollama pull qwen:0.5b    # 轻量级中文模型
ollama pull llama2       # 轻量级英文模型
ollama pull mistral      # 另一个选择

# 3. 启动 Ollama 服务（保持运行）
ollama serve

# 4. 配置环境变量（新开终端）
export OLLAMA_MODEL=qwen:0.5b    # 默认：qwen2.5:0.5b
export OLLAMA_BASE_URL=http://localhost:11434
```

### 5. 启动 Gradio 网页
```bash
python scripts/app.py
```

浏览器访问：  
👉 [http://127.0.0.1:7860](http://127.0.0.1:7860)

### 6. 其他工具使用

```bash
# 预处理文档（支持 PDF/DOCX/TXT）
python scripts/preprocess.py --chunk-size 400 --overlap 80

# 评估检索质量
python scripts/eval_retrieval.py --topk 3,5,10

# 评估完整 RAG 系统
python scripts/rag_eval.py --topk 3

# 使用本地检索基线
python scripts/local_baseline.py --model distiluse-base-multilingual-cased-v2
```

---

## 👩‍💻 作者
- GitHub: [Estherzzt](https://github.com/Estherzzt)  
