
# FibGuard

### AI Evaluation & Runtime Guardrails Platform

![Python](https://img.shields.io/badge/Python-3.14-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688)
![Ollama](https://img.shields.io/badge/LLM-Ollama-black)
![Tests](https://img.shields.io/badge/Tests-146%20Passed-brightgreen)
![Status](https://img.shields.io/badge/Status-In%20Development-orange)

## Overview

FibGuard is an AI evaluation and security platform designed
to improve the reliability, safety, and trustworthiness of
Large Language Model (LLM) applications.

It combines evidence-based factual verification, security
detectors, response quality evaluation, and configurable
policy decisions into a modular backend architecture.

The long-term objective is to provide a unified runtime
security and evaluation layer for LLM-powered applications
and autonomous AI agents.

## Problem Statement

Large Language Models introduce several challenges:

- Hallucinated or unsupported factual claims
- Prompt injection attacks
- Sensitive information leakage
- Toxic and harmful content
- Inconsistent response quality
- Limited visibility into AI application behavior
- Lack of standardized evaluation and security policies

FibGuard aims to address these challenges through a
centralized evaluation and guardrail framework.

## Key Features

| Feature | Status |
|---|---|
| Local LLM integration | Implemented |
| Response quality evaluation | Implemented |
| Knowledge base ingestion | Implemented |
| BM25 evidence retrieval | Implemented |
| Evidence-based factual verification | Implemented |
| Prompt injection detection | Implemented |
| PII detection and redaction | Implemented |
| Toxicity detection | Implemented |
| Configurable policy engine | Implemented |
| Unified guardrail orchestrator | Planned |
| Runtime API enforcement | Planned |
| Automated AI regression testing | Planned |
| Monitoring dashboard | Planned |
| External AI agent integration | Planned |

## Target System Architecture

The following diagram represents the intended architecture.
Runtime orchestration and enforcement are under development.

```mermaid
flowchart TD
    A[User or External AI Agent] --> B[FastAPI Gateway]
    B --> C[Input Guardrails]

    C --> D[Prompt Injection Detection]
    C --> E[PII Detection]
    C --> F[Toxicity Detection]

    D --> G[Policy Engine]
    E --> G
    F --> G

    G --> H{Policy Decision}

    H -->|Block| I[Reject Request]
    H -->|Review| J[Review Queue]
    H -->|Allow| K[Ollama LLM]

    K --> L[Response Evaluation]

    L --> M[Quality Evaluation]
    L --> N[Factual Verification]
    L --> O[Output Guardrails]

    P[Knowledge Base] --> Q[BM25 Retrieval]
    Q --> N

    M --> R[Final Policy Decision]
    N --> R
    O --> R

    R --> S[Controlled Response Release]
    R --> T[Monitoring and Analytics]
```

## Technology Stack

| Layer | Technology |
|---|---|
| Programming Language | Python |
| Backend Framework | FastAPI |
| Data Validation | Pydantic |
| LLM Runtime | Ollama |
| Language Model | Qwen2.5:3B |
| Evidence Retrieval | BM25 |
| Security Detection | Regex and heuristic rules |
| Database | SQLite |
| Testing | Pytest |
| API Documentation | Swagger / OpenAPI |
| Version Control | Git and GitHub |

## Security Modules

### Prompt Injection Detection

Identifies suspicious instruction patterns, including:

- Instruction overrides
- System prompt extraction
- Role manipulation
- Jailbreak attempts
- Secret extraction
- Safety bypass attempts
- Indirect injection patterns

### PII Detection and Redaction

Detects supported sensitive information patterns:

- Email addresses
- Indian phone numbers
- Aadhaar numbers
- PAN numbers
- Passport numbers
- Payment card numbers
- Bank account numbers
- IP addresses
- UPI IDs
- IFSC codes
- Explicitly labelled API keys and passwords

Includes checksum validation for supported identifiers
and masking of detected sensitive values.

### Toxicity Detection

Identifies patterns associated with:

- Profanity
- Personal insults
- Harassment
- Hate speech
- Violent threats
- Sexual harassment
- Self-harm indicators

Self-harm indicators are handled through supportive
review recommendations rather than punitive classification.

### Evidence-Based Factual Verification

The verification pipeline:

1. Extracts factual claims from an AI response.
2. Retrieves relevant knowledge base passages.
3. Evaluates claims against retrieved evidence.
4. Assigns evidence-based verdicts.
5. Calculates a heuristic factual risk score.

Supported verdicts:

- SUPPORTED
- CONTRADICTED
- INSUFFICIENT_EVIDENCE

Insufficient evidence does not necessarily mean a
claim is false.

## Configurable Policy Engine

FibGuard supports three security policy profiles.

| Policy | Description |
|---|---|
| Permissive | Lower sensitivity with essential safeguards |
| Balanced | Default security and usability configuration |
| Strict | High-sensitivity security configuration |

Available policy decisions:

- ALLOW
- REVIEW
- BLOCK

Decision precedence:

BLOCK > REVIEW > ALLOW

The policy engine combines individual detector decisions
with weighted heuristic risk aggregation.

Actual runtime enforcement is under development.

## Project Structure

```text
fibguard/
├── backend/
│   ├── app/
│   │   ├── api/
│   │   ├── core/
│   │   ├── models/
│   │   ├── services/
│   │   │   ├── evidence/
│   │   │   ├── guardrails/
│   │   │   ├── evaluation_service.py
│   │   │   ├── ollama_service.py
│   │   │   └── storage_service.py
│   │   └── main.py
│   ├── tests/
│   │   ├── evidence/
│   │   └── guardrails/
│   └── requirements.txt
├── data/
├── .gitignore
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.14
- Git
- Ollama
- VS Code (recommended)

### Clone the Repository

```bash
git clone https://github.com/gagan-gag/fibguard.git
cd fibguard
```

### Create a Virtual Environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Install Dependencies

```powershell
pip install -r backend/requirements.txt
```

### Download the Language Model

```bash
ollama pull qwen2.5:3b
```

Ensure the Ollama service is running.

### Start the Backend

```powershell
cd backend
uvicorn app.main:app --reload
```

### API Documentation

Swagger UI:

http://localhost:8000/docs

ReDoc:

http://localhost:8000/redoc

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /api/v1/health | Application health |
| GET | /api/v1/models | Available LLM models |
| POST | /api/v1/generate | Generate an AI response |
| POST | /api/v1/evaluate | Evaluate response quality |
| POST | /api/v1/verify | Evidence-based factual verification |
| GET | /api/v1/evaluations | Evaluation history |

## Testing

Run the complete automated test suite:

```powershell
cd backend
python -m pytest -v
```

### Latest Verified Test Results

| Module | Passed Tests |
|---|---:|
| Response Quality Evaluation | 6 |
| Document Ingestion | 9 |
| Evidence Retrieval | 8 |
| Factual Verification | 9 |
| Prompt Injection Detection | 21 |
| PII Detection | 29 |
| Toxicity Detection | 29 |
| Policy Engine | 35 |
| Total | 146 |

Latest local regression test result:

146 passed in 0.90 seconds

Verified on November 28, 2026.

Passing unit tests demonstrate tested implementation
behavior, not real-world detection accuracy.

## Development Roadmap

- [x] Core backend and LLM integration
- [x] Response quality evaluation
- [x] Knowledge base ingestion
- [x] Evidence retrieval
- [x] Factual verification implementation
- [x] Prompt injection detection
- [x] PII detection and redaction
- [x] Toxicity detection
- [x] Configurable policy engine
- [ ] Extended live factual verification validation
- [ ] Unified guardrail orchestrator
- [ ] Runtime API enforcement
- [ ] Security benchmarking
- [ ] Automated AI regression testing
- [ ] Monitoring dashboard
- [ ] External AI agent integration
- [ ] Docker deployment
- [ ] CI/CD pipeline

## Future Scope

- Semantic and hybrid evidence retrieval
- Neural factual verification models
- Advanced adversarial attack detection
- Multi-model evaluation
- AI agent trajectory evaluation
- Automated evaluation dataset generation
- Real-time security monitoring
- Enterprise policy management
- Production-grade API gateway

## Limitations

FibGuard is currently a research and engineering prototype.

Its security detectors are primarily rule-based and may
produce false positives and false negatives.

Risk scores are heuristic indicators rather than
calibrated probabilities.

Factual verification depends on knowledge base coverage,
retrieval quality, and language model reliability.

The current generation API does not yet enforce the
complete guardrail pipeline.

FibGuard should not be treated as a standalone production
security boundary.

## Author

**Gagan R**

---

**FibGuard — Building safer and more reliable AI systems.**
