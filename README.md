# Legal & Financial Compliance Auditor

A production-grade **self-correcting AI auditor** for legal contracts and financial statements. Upload any legal or financial document and the system automatically checks it against compliance rules (GDPR, SOX, AML, IFRS, and more), flags violations, and generates a detailed report — all powered by a cyclic AI agent that reviews and corrects its own output.

---

## What This Project Does

Most compliance tools just keyword-search documents. This system is different — it **understands** the document, retrieves the most relevant rules from a vector database, and uses an LLM to reason about whether each section of the document violates those rules. A second AI agent (the Critic) then reviews the findings for hallucinations, missed sections, and incorrect severity levels. If the quality isn't good enough, it loops back and tries again — automatically.

The result is a structured JSON report + PDF that lists every compliance violation found, with evidence, severity, and a suggested fix.

---

## How It Works — The Flow

When you upload a document, it passes through five stages in order:

### Stage 1 — Router (Parse & Classify)
The document (PDF, DOCX, or TXT) is read and split into text chunks of ~1000 characters each. The LLM looks at the first 2000 characters and classifies the document type: `contract`, `financial_statement`, `regulatory_filing`, `policy`, or `unknown`. This classification determines which compliance rules to search in the next stage.

### Stage 2 — Retriever (Find Relevant Rules)
Each text chunk is converted into a vector embedding (a numerical representation of its meaning). These embeddings are used to search a Qdrant vector database that holds 79 pre-loaded compliance rules. The search runs in parallel across all chunks and returns the most semantically similar rules — not just keyword matches. For example, a clause about "data retention" would automatically pull in GDPR Article 5 and 17, even if those exact words aren't in the document.

### Stage 3 — Auditor (Find Violations)
The LLM receives the document chunks alongside the retrieved compliance rules and produces a list of structured findings. Each finding includes:
- Which rule was violated
- The exact text from the document that caused the violation
- Severity level (critical / high / medium / low / info)
- A suggested fix

### Stage 4 — Critic (Review & Score)
A second LLM agent reviews the Auditor's findings and assigns a confidence score between 0 and 1. It checks for:
- **Hallucinations** — did the Auditor cite a rule that doesn't actually apply?
- **Missed sections** — are there parts of the document the Auditor didn't address?
- **Wrong severity** — is a critical issue being marked as low?

If the confidence score is **below 0.85**, the Critic sends specific feedback back to the Auditor and the process repeats — up to a maximum of 3 iterations. This is the self-correction loop.

### Stage 5 — Formatter (Generate Report)
Once the Critic approves the findings (or the iteration limit is reached), the Formatter compiles everything into:
- A **structured JSON report** with all findings, scores, and metadata
- A **PDF report** ready for download

---

## The Self-Correction Loop

```
Document uploaded
      │
      ▼
  Router ──► Retriever ──► Auditor ──► Critic
                                │          │
                                │    score ≥ 0.85
                                │    or 3rd attempt
                                │          │
                                │          ▼
                                └────── Formatter ──► JSON + PDF Report
                                (loop back if score < 0.85)
```

The loop runs at most 3 times. On each retry, the Auditor receives the Critic's specific feedback about what was wrong, so each iteration is smarter than the last.

---

## Compliance Rules Covered

The system has 6 compliance collections pre-loaded in the vector database, covering 79 rules total:

| Collection | What It Covers |
|-----------|----------------|
| `gdpr_rules` | GDPR Articles 5–22, data subject rights, cross-border transfers |
| `sox_rules` | Sarbanes-Oxley Sections 302, 404, 802 — financial controls & reporting |
| `aml_rules` | Anti-Money Laundering, KYC, BSA, FinCEN, FATF guidelines |
| `ifrs_rules` | IFRS 9/15/16, IAS 1/12/36, ASC 606/842 accounting standards |
| `legal_rules` | General legal compliance — jurisdiction, liability, IP, force majeure |
| `contract_standards` | Contract drafting standards — definitions, obligations, termination |

---

## Project Structure

```
src/auditor/
│
├── api/                    ← FastAPI HTTP layer (routes, request/response models)
│   ├── app.py              ← App startup, middleware, Qdrant connection
│   └── routes/
│       ├── audit.py        ← POST /audit/run, GET /audit/{job_id}
│       ├── health.py       ← GET /health, GET /ready
│       └── documents.py    ← POST /documents/ingest, GET /collections
│
├── graph/                  ← The AI brain (LangGraph workflow)
│   ├── state.py            ← AuditState — the data that flows between all nodes
│   ├── graph.py            ← Wires nodes together + self-correction loop logic
│   └── nodes/
│       ├── router.py       ← Stage 1: Parse document, classify type
│       ├── retriever.py    ← Stage 2: Embed chunks, search Qdrant
│       ├── auditor.py      ← Stage 3: LLM finds compliance violations
│       ├── critic.py       ← Stage 4: LLM scores findings, triggers retry
│       └── formatter.py    ← Stage 5: Build JSON + PDF report
│
├── parsers/                ← PDF, DOCX, TXT/MD document parsers
├── llm/                    ← OpenAI and Anthropic provider wrappers
├── vectorstore/            ← Qdrant client, embeddings, similarity search
├── reporting/              ← JSON and PDF report generation
└── config.py               ← All settings loaded from .env
```

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| AI Orchestration | LangGraph (cyclic state graph with self-correction) |
| LLM | OpenAI GPT-4o (default) or Anthropic Claude |
| Vector Database | Qdrant (Docker, self-hosted) |
| Embeddings | OpenAI `text-embedding-3-small` |
| API | FastAPI + Uvicorn (fully async) |
| Document Parsing | PyMuPDF (PDF), python-docx (DOCX) |
| PDF Reports | ReportLab |
| Configuration | pydantic-settings (reads from `.env`) |
| Logging | structlog (JSON in production, pretty in development) |
| Evaluation | RAGAS (faithfulness, context precision/recall) |
| Packaging | uv |
| Tests | pytest + pytest-asyncio (66 tests, all passing) |

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/v1/audit/run` | Submit async audit job — returns `job_id` immediately |
| `POST` | `/api/v1/audit/run/sync` | Submit and wait — returns full result (best for small docs) |
| `GET`  | `/api/v1/audit/{job_id}` | Poll job status and get result |
| `GET`  | `/api/v1/audit/{job_id}/report.pdf` | Download PDF audit report |
| `POST` | `/api/v1/documents/ingest` | Add new compliance rules to Qdrant |
| `GET`  | `/api/v1/documents/collections` | List all collections and vector counts |
| `GET`  | `/health` | Liveness check — is the app running? |
| `GET`  | `/ready` | Readiness check — is Qdrant connected? |

Interactive API docs available at: **http://localhost:8000/docs**

---

## Configuration

All settings are controlled via environment variables in a `.env` file. Copy `.env.example` to get started:

```
LLM_PROVIDER=openai                    # "openai" or "anthropic"
OPENAI_API_KEY=sk-...                  # Required for OpenAI
ANTHROPIC_API_KEY=sk-ant-...           # Required for Anthropic
EMBEDDING_PROVIDER=openai              # "openai" or "sentence_transformers"
CONFIDENCE_THRESHOLD=0.85              # Critic quality gate (0.0–1.0)
MAX_ITERATIONS=3                       # Max self-correction attempts
QDRANT_HOST=localhost                  # Qdrant host
```
