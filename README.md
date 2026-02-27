# Legal & Financial Compliance Auditor

A production-grade **self-correcting** AI auditor for legal contracts and financial statements, built with **LangGraph**, **Claude (Anthropic)** or **OpenAI**, **Qdrant**, and **FastAPI**.

## Architecture — Cyclic LangGraph

```
START → Router/Parser → RAG Retriever → Auditor Agent → Critic Agent ──→ Formatter → END
                                               ↑              │ score<0.85
                                               └──────────────┘ (max 3 iterations)
```

| Node | Role |
|------|------|
| **Router** | Parses PDF/DOCX/TXT/MD → chunks → classifies document type |
| **Retriever** | Embeds chunks → similarity search against Qdrant compliance DB |
| **Auditor** | Claude compares chunks vs rules → structured findings (JSON) |
| **Critic** | Detects hallucinations, missed sections, low-confidence → score |
| **Formatter** | Compiles verified findings → JSON report + PDF |

### The Self-Correction Loop
The Critic scores the Auditor's output (0–1). If score < 0.85, it feeds back exactly *what was wrong* (hallucinated rule IDs, skipped sections) and the Auditor retries — up to 3 iterations. This is provably measurable with RAGAS.

## Quick Start

```bash
# 1. Clone and configure
cp .env.example .env
# Edit .env — add your ANTHROPIC_API_KEY

# 2. Install dependencies
make dev

# 3. Start services
make up                      # Qdrant + FastAPI via Docker Compose

# 4. Seed the compliance database (run once)
make seed                    # Loads 6 compliance collections into Qdrant

# 5. Verify
curl http://localhost:8000/ready
# → {"status":"ok","qdrant_connected":true,...}

# 6. Audit a document
curl -s -X POST http://localhost:8000/api/v1/audit/run/sync \
  -H "Content-Type: application/json" \
  -d '{
    "filename": "contract.pdf",
    "content_base64": "'$(base64 -i your_contract.pdf)'"
  }' | python -m json.tool

# 7. Download the PDF report
curl -o report.pdf http://localhost:8000/api/v1/audit/{job_id}/report.pdf
```

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/v1/audit/run` | Submit async audit (returns job_id) |
| `POST` | `/api/v1/audit/run/sync` | Synchronous audit (waits for result) |
| `GET`  | `/api/v1/audit/{job_id}` | Poll job status + result |
| `GET`  | `/api/v1/audit/{job_id}/report.pdf` | Download PDF report |
| `POST` | `/api/v1/documents/ingest` | Ingest compliance doc into Qdrant |
| `GET`  | `/api/v1/documents/collections` | List all collections + vector counts |
| `GET`  | `/health` | Liveness check |
| `GET`  | `/ready` | Readiness check (Qdrant ping) |

Interactive docs: http://localhost:8000/docs

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Orchestration | LangGraph 0.2+ (cyclic state graph) |
| LLM (primary) | Claude via `langchain-anthropic` |
| LLM (optional) | GPT-4o via `langchain-openai` (set `LLM_PROVIDER=openai`) |
| Vector DB | Qdrant (Docker, self-hosted) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (local, no API cost) |
| API | FastAPI + uvicorn (async throughout) |
| PDF parsing | PyMuPDF (fitz) |
| PDF reports | ReportLab |
| Config | pydantic-settings |
| Logging | structlog (JSON in prod, pretty in dev) |
| Evaluation | RAGAS (faithfulness, context precision/recall) |
| Packaging | uv |

## Configuration

All settings via environment variables (see `.env.example`):

```bash
LLM_PROVIDER=anthropic          # or "openai"
ANTHROPIC_API_KEY=sk-ant-...
ANTHROPIC_MODEL=claude-opus-4-6
CONFIDENCE_THRESHOLD=0.85       # critic quality gate (0.0–1.0)
MAX_ITERATIONS=3                # hard cap on self-correction loops
EMBEDDING_PROVIDER=sentence_transformers
QDRANT_HOST=localhost
```

## Running Tests

```bash
make test             # all tests + coverage report
make test-unit        # unit tests only (no Docker needed)
make test-integration # integration tests
```

## Compliance Collections

| Collection | Contents |
|-----------|---------|
| `legal_rules` | General legal compliance rules |
| `contract_standards` | Contract drafting standards (CS-001 through CS-015) |
| `sox_rules` | Sarbanes-Oxley requirements (Section 302, 404, 802...) |
| `gdpr_rules` | GDPR Articles 5–22 + Chapter V transfers |
| `aml_rules` | AML/KYC/BSA guidelines (FinCEN, FATF) |
| `ifrs_rules` | IFRS 9/15/16, IAS 1/12/36, ASC 606/842 |

## RAGAS Evaluation

```bash
# After running an audit, save the JSON report:
curl http://localhost:8000/api/v1/audit/{job_id} > report.json

# Run RAGAS metrics:
PYTHONPATH=src python -m auditor.evaluation.ragas_eval report.json
```

## Makefile Commands

```
make up           Start Docker services
make down         Stop all containers
make seed         Load compliance rules into Qdrant
make seed-reset   Drop collections and re-seed
make test         Run full test suite
make lint         ruff + mypy
make format       Auto-format
make logs         Tail app logs
make qdrant-ui    Open Qdrant dashboard
```
