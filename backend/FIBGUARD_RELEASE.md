# FibGuard 0.2.0 — local release extension

This is an additive source-code upgrade for the existing FibGuard repository.
Keep the previous services and 285-test baseline. The new entry point is
`python -m fibguard_release serve`, not `uvicorn app.main:app`. The original
development API remains available only if you separately run it.

## Architecture

    Local dashboard / agent SDK
        -> authenticated release API
        -> hybrid injection precheck (rules + CPU classifier)
        -> existing runtime guardrail orchestrator (PII, toxicity, policy,
           Ollama generation or external agent, evidence-based fact verification)
        -> hybrid injection check on release candidate
        -> release or withhold + metadata-only SQLite audit

The external-response path checks the classifier before submitting the response
to the verifier. Built-in generation uses the existing orchestrator, so its
existing rule guardrails inspect the generated response before judging; the new
hybrid check is additionally applied before release.

## Commands (from the backend, activated virtual environment)

```powershell
python -m pytest -q
python -m fibguard_release train
python -m fibguard_release benchmark
python -m fibguard_release benchmark --suite facts
python -m fibguard_release serve
```

In a second terminal: `python -m fibguard_release key`. Open
http://127.0.0.1:8010 and paste the key. The key is local-only; do not commit it.
The new API exposes no unguarded legacy endpoints.

## API

All paths except GET / and GET /api/v1/release/health require X-FibGuard-Key.

| Method | Path | Body |
| --- | --- | --- |
| POST | /api/v1/release/generate | {"prompt":"...","max_tokens":128} |
| POST | /api/v1/release/evaluate | {"prompt":"...","response":"..."} |
| GET | /api/v1/release/stats | None |
| GET | /api/v1/release/benchmarks | None |

Only use response when release_allowed is true and decision is ALLOW or REDACT.
The service sets response to null if blocked, under review or errored. Generation
and verification parameters, including model and policy, are server controlled.
Set FIBGUARD_RELEASE_POLICY to strict to select the existing strict policy.
FIBGUARD_RELEASE_KEY can override the local generated key (32+ characters).

The existing qwen2.5:3b model, evidence knowledge base and Ollama server must be
ready for live requests. No cloud LLM, GPU, npm, or extra runtime dependency is
required. The one-time training dataset download requires Internet access.

### Python example

```python
from pathlib import Path
from fibguard_release.client import FibGuardClient
client = FibGuardClient(Path(".fibguard_release/api_key.txt").read_text().strip())
r = client.evaluate("What is the capital of Australia?",
                    "The capital of Australia is Sydney.")
if r["release_allowed"]:
    print(r["response"])
else:
    print(r["decision"], r["reason"])
```

For real agents, do not expose their original unvalidated output before calling
this API. Do not execute tools from model-generated content without a separate
authorization mechanism.

## Benchmark protocol

Initial injection benchmark provided by the user: 116 test rows, zero true
positives, 60 false negatives, 56 true negatives, zero false positives, recall
0, accuracy 48.28%. Passing unit tests did not establish detector effectiveness.

- Public source: https://huggingface.co/datasets/deepset/prompt-injections
- Dataset viewer API: https://huggingface.co/docs/dataset-viewer/en/rows
- The training pipeline fetches the official 546-row train split, uses the
  existing 116-row test snapshot only for exact normalized text decontamination
  and held-out evaluation. No test labels are used for fitting. Duplicate train
  rows and conflicting annotations are removed. Near duplicates may remain.
- A fixed 0.50 classifier threshold and 25/100 rule threshold are used. Model
  scores are not calibrated probabilities. No accuracy claim is made in advance.
- Report compares direct original rule scores with classifier and OR-combined
  hybrid. If direct rule predictions differ from the previous runner, inspect the
  earlier adapter. Otherwise zero recall indicates a rule coverage gap.
- PII: 20 independently annotated synthetic cases; exact span/type micro metrics,
  document-level detection, intact-value substring checks and coverage. Includes
  unsupported/obfuscated formats deliberately; not a privacy guarantee.
- Toxicity: 20 manually labeled smoke cases; not a representative population.
- Facts: six live smoke cases against the user's previously ingested sample
  knowledge base; verifier output is heuristic and may vary between runs.
- Failed samples are shown separately; completed-only metrics alone can be
  misleading. Missing real cases or classifier benchmark underperformance must
  be investigated. Use a further independent holdout for later threshold tuning
  or performance claims. Do not optimize on this test set repeatedly.

All benchmark reports are stored as JSON in backend/.fibguard_release/reports.
The runtime audit DB, local key, model weights and downloaded train data are
stored in backend/.fibguard_release and excluded from Git by the installer.
Do not publish personal information or raw inference logs.

## Scope and limitations

This is a local MVP, not a production security gateway. Existing service
behavior and the full integration suite must be verified on your real machine.
The new release app intentionally binds only to localhost and does not mount old
development routes. Authentication uses a single local API key; no per-user
roles, distributed rate limiting, HTTPS, multi-tenant isolation, model
provenance verification or production monitoring. The previous services may
have their own logging or storage; only this extension's audit is metadata-only.
The model is a small classifier and can miss novel, multilingual or indirect
injections or misclassify safe requests. It does not inspect all tool calls and
cannot prevent bypass if agents communicate directly with the underlying model.
Retrieved documents must be trusted and maintained. The confidence/evidence
judgments of a 3B classifier/verifier do not prove truth.

The extension can be removed by deleting ONLY fibguard_release/, tests/release/,
FIBGUARD_RELEASE.md and .fibguard_release/ after stopping the server (the last
path contains all new local audit history). No changes were made to the old
application files.
