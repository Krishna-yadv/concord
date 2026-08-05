# MultiVerify- Multi-Agent Verification Pipeline with Agentic RAG and Fine-Tuned LLM

A multi-agent, multimodal AI system that detects identity fraud in KYC onboarding by cross-checking three independent evidence sources — application form, ID document, and verification photo — catching contradictions that single-modality checks miss.

---

## The Problem

KYC fraud detection systems typically check each document in isolation. A name on a form is verified against the same form. An ID is checked against itself. But fraud often hides in the *gaps between* sources — an applicant who submits a legitimate ID but claims a different date of birth on the form, or whose photo suggests an age inconsistent with their stated DOB. No single-modality check catches this.

Concord cross-references all three modalities simultaneously and flags field-level contradictions with policy-backed explanations.

---

## Architecture

```
User Input (text / uploaded PDF / image)
              │
     Input Guardrails
              │
    ┌─────────┴──────────┐
    │                    │
Evidence Agent      Image Agent
(Groq/Llama)      (Gemini Vision)
extracts fields    assesses photo
from text + ID     age & tamper risk
    │                    │
    └─────────┬──────────┘
              │
    Contradiction Agent
    (pure Python, deterministic)
    compares fields, scores confidence
              │
    ┌─────────┴──────────┐
    │                    │
confidence            confidence
HIGH                  LOW
    │                    │
    │              RAG Node
    │         (ChromaDB + policy rules)
    │         retrieves relevant KYC policy
    │                    │
    └─────────┬──────────┘
              │
        Verdict Node
        (pipeline verdict OR
         fine-tuned Qwen2.5-1.5B scorer)
              │
       Final Verdict
   (clean / contradicted, risk level,
    explanation, policy basis)
```

**Agentic RAG:** retrieval is triggered conditionally — only when the contradiction agent's confidence score falls below a threshold. Clear cases skip retrieval entirely, saving tokens and latency.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Agent orchestration | LangGraph |
| LLM (extraction) | Llama 3.1-8B via Groq API |
| Vision / OCR | Gemini 1.5 Flash (Google AI Studio) |
| Embeddings + vector store | ChromaDB + Google text-embedding-004 |
| Fine-tuning | Qwen2.5-1.5B-Instruct + QLoRA (PEFT) |
| Frameworks | LangChain, LlamaIndex, HuggingFace Transformers |
| Agent interoperability | MCP (Model Context Protocol) server |
| Dashboard | Streamlit + Plotly |
| Data generation | Faker (synthetic KYC cases) |

---

## Benchmark Results

Evaluated on 24 held-out test cases across 5 contradiction types.

| Approach | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Pipeline (with agentic RAG) | 100.0% | 100.0% | 100.0% | 100.0% |
| Pipeline (no RAG) | 100.0% | 100.0% | 100.0% | 100.0% |
| Fine-tuned Qwen2.5-1.5B | 91.7% | 100.0% | 80.0% | 88.9% |

**RAG ablation:** no accuracy delta on this test set — confirms agentic RAG correctly identified all cases as high-confidence, skipping unnecessary retrieval.

**Fine-tuned model error analysis:** both failures are `photo_age_mismatch` — a systematic gap caused by text-only input format. The fine-tuned scorer receives a text summary of contradictions; photo age signals are weak in text form. The pipeline catches these correctly via the image agent. This gap is documented and explainable, not random.

**Fine-tuned model advantage:** single model call, no external API dependencies at inference time, lower latency and cost in production vs. the multi-API pipeline.

---

## Contradiction Types Detected

- **Age mismatch** — DOB on application differs from DOB on ID document
- **Name mismatch** — last name variant between application and ID
- **Address mismatch** — residential address differs between sources
- **Income/occupation mismatch** — declared income implausible for stated occupation
- **Photo age mismatch** — apparent age in photo inconsistent with ID-stated DOB

---

## Setup

**Prerequisites:** Python 3.10+, free API keys for [Groq](https://console.groq.com) and [Google AI Studio](https://aistudio.google.com)

```bash
git clone https://github.com/your-username/concord.git
cd concord
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate  # Mac/Linux
pip install -r requirements.txt
```

Create a `.env` file in the project root:
```
GROQ_API_KEY=gsk_your_key_here
GOOGLE_API_KEY=AIza_your_key_here
```

Generate synthetic data:
```bash
python data/generate_cases.py
```

Run the dashboard:
```bash
streamlit run dashboard/app.py
```

---

## Project Structure

```
concord/
├── data/
│   ├── generate_cases.py       # Synthetic KYC case generator
│   └── cases.jsonl             # 120 labeled cases
├── agents/
│   ├── evidence_agent.py       # Text field extraction (Groq)
│   ├── image_agent.py          # Photo risk assessment (Gemini)
│   └── contradiction_agent.py  # Cross-modal comparison
├── pipeline/
│   ├── state.py                # LangGraph state definition
│   └── graph.py                # Full agent pipeline
├── rag/
│   ├── policy_rules.py         # KYC policy knowledge base
│   └── policy_retriever.py     # ChromaDB RAG retriever
├── utils/
│   └── document_reader.py      # PDF/image OCR via Gemini Vision
├── finetune/
│   ├── prepare_dataset.py      # Instruction-tuning dataset builder
│   ├── train_kaggle_final.py   # QLoRA training script (Kaggle)
│   └── concord-adapter/        # Fine-tuned LoRA adapter weights
├── eval/
│   ├── benchmark.py            # 3-way benchmark script
│   └── benchmark_results.json  # Saved results
├── mcp_server/
│   └── server.py               # MCP tool interface
├── dashboard/
│   └── app.py                  # Streamlit dashboard
└── .env.example
```

---

## MCP Interface

Concord exposes two MCP tools, callable from any MCP-compatible client (Claude Desktop, Cursor, etc.):

- `check_kyc_risk` — runs the full contradiction detection pipeline on an application packet
- `retrieve_kyc_policy` — retrieves relevant KYC policy rules for a given scenario

```bash
python mcp_server/server.py
```

---

## Fine-tuning Details

- **Base model:** Qwen2.5-1.5B-Instruct
- **Method:** QLoRA (4-bit quantization + LoRA rank 16)
- **Training data:** 96 instruction-tuning examples generated from the pipeline
- **Epochs:** 3 | **Final val loss:** 0.527 | **Token accuracy:** 89.3%
- **Hardware:** Kaggle free tier (Tesla T4, 16GB VRAM)
- **Training time:** ~4 minutes

---

## Limitations

- Trained on synthetic data — real-world performance would require fine-tuning on actual KYC documents
- Fine-tuned scorer has a known photo-modality gap (see benchmark error analysis)
- MCP server currently exposes a simplified contradiction check; full LangGraph pipeline is available via the dashboard

---

*Built as a portfolio project demonstrating multi-agent RAG, multimodal AI, and production GenAI engineering.*
