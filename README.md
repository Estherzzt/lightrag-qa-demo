# 📚 Academic RAG Assistant (LightRAG + Local Baseline)

**Language**: English | [中文](README_zh.md)  

A lightweight RAG demo built with **LightRAG** and **FAISS** for local retrieval.  
Supports both **Chinese and English QA** with a simple **Gradio web UI**, no API Key required.  

---

## ✨ Features
- 🔍 Multi-tier Retrieval & Generation:
  - Local Vector Search: `sentence-transformers` + `faiss`
  - OpenAI Generation (optional): Enhanced answers with API key
  - Ollama Local Models (optional): Local small models as fallback
  - Basic Retrieval: Baseline mode without any APIs
- 🌐 Full-featured Gradio Interface:
  - File Upload & Preprocessing: PDF, DOCX, TXT support
  - Real-time QA: Retrieve contexts + Generate answers
  - Auto Analysis: Keyword coverage, answer quality metrics
- � Evaluation Toolkit:
  - Retrieval Quality: Top-K accuracy metrics
  - RAG System Evaluation: End-to-end QA testing
  - Answer Analysis: Length, numerics, similarity etc.
- 📝 Flexible Data Management:
  - Multiple Formats: PDF, DOCX, TXT
  - Auto Preprocessing: Clean, chunk, index
  - Tiered Storage: raw → processed → corpus
- 🌍 Bilingual Support:
  - Smart Language Detection
  - Context-aware Answers
  - Bilingual Test Suite

---

## 🚀 Quick Start

### 1. Clone repo
```bash
git clone https://github.com/Estherzzt/lightrag-qa-demo.git
cd lightrag-qa-demo
```

### 2. Create environment & install dependencies
Recommended: [Miniforge](https://github.com/conda-forge/miniforge)
```bash
conda create -n lightrag python=3.10 -y
conda activate lightrag
pip install -r requirements.txt
```

### 3. Prepare data
```text
The IS-LM model describes the equilibrium between the goods market and the money market.
The IS curve shows the relationship between interest rates and output.
The LM curve shows the relationship between interest rates and money supply.
```

### 4. Optional Configuration
```bash
# OpenAI Setup (Optional)
export OPENAI_API_KEY=your_key_here
export OPENAI_MODEL=gpt-4     # default: gpt-4o-mini

# Ollama Setup (Optional)
# 1. Install Ollama
brew install ollama    # macOS
# curl https://ollama.ai/install.sh | sh   # Linux

# 2. Pull and Run Model (choose one)
ollama pull qwen:0.5b    # lightweight Chinese model
ollama pull llama2       # lightweight English model
ollama pull mistral      # another option

# 3. Start Ollama Service (keep running)
ollama serve

# 4. Configure Environment (new terminal)
export OLLAMA_MODEL=qwen:0.5b    # default: qwen2.5:0.5b
export OLLAMA_BASE_URL=http://localhost:11434
```

### 5. Launch Gradio app
```bash
python scripts/app.py
```

Open browser:  
👉 [http://127.0.0.1:7860](http://127.0.0.1:7860)

### 6. Additional Tools

```bash
# Preprocess Documents (PDF/DOCX/TXT)
python scripts/preprocess.py --chunk-size 400 --overlap 80

# Evaluate Retrieval Quality
python scripts/eval_retrieval.py --topk 3,5,10

# Evaluate Full RAG System
python scripts/rag_eval.py --topk 3

# Use Local Retrieval Baseline
python scripts/local_baseline.py --model distiluse-base-multilingual-cased-v2
```

---

## 👩‍💻 Author
- GitHub: [Estherzzt](https://github.com/Estherzzt)  
- Project type: Graduate-level project / CV showcase  
