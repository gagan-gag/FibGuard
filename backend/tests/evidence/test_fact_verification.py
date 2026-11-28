
import asyncio
import json

import pytest

from app.services.evidence.fact_verification_service import (
    FactVerificationService,
    FactVerificationError,
)


class FakeOllama:

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    async def generate(self, **kwargs):
        self.calls += 1

        if not self.responses:
            raise RuntimeError("No mock response available.")

        return self.responses.pop(0)


class FakeRetriever:

    def __init__(self, results):
        self.results = results
        self.queries = []

    def search(self, query, top_k=3):
        self.queries.append((query, top_k))
        return self.results[:top_k]


@pytest.fixture
def sample_evidence():
    return [
        {
            "chunk_id": 1,
            "document_id": "doc_001",
            "filename": "sample.txt",
            "relative_path": "sample.txt",
            "content": "The capital city of Australia is Canberra.",
            "score": 0.89,
        }
    ]


def test_supported_claim(sample_evidence):

    ollama = FakeOllama([
        json.dumps({
            "claims": [
                "The capital city of Australia is Canberra."
            ]
        }),
        json.dumps({
            "verdict": "SUPPORTED",
            "reasoning": "The passage directly states the claim.",
            "confidence": 0.95,
            "evidence_indices": [1],
        }),
    ])

    retriever = FakeRetriever(sample_evidence)

    service = FactVerificationService(
        ollama=ollama,
        retriever=retriever
    )

    result = asyncio.run(service.verify(
        prompt="What is the capital of Australia?",
        response="The capital city of Australia is Canberra."
    ))

    assert result["status"] == "PASS"
    assert result["supported_count"] == 1
    assert result["contradicted_count"] == 0

    claim = result["claims"][0]

    assert claim["verdict"] == "SUPPORTED"
    assert claim["evidence"][0]["is_cited"] is True


def test_contradicted_claim(sample_evidence):

    ollama = FakeOllama([
        json.dumps({
            "claims": [
                "Sydney is the capital of Australia."
            ]
        }),
        json.dumps({
            "verdict": "CONTRADICTED",
            "reasoning": (
                "The evidence identifies Canberra as Australia's capital."
            ),
            "confidence": 0.91,
            "evidence_indices": [1],
        }),
    ])

    retriever = FakeRetriever(sample_evidence)

    service = FactVerificationService(
        ollama=ollama,
        retriever=retriever
    )

    result = asyncio.run(service.verify(
        prompt="What is the capital of Australia?",
        response="Sydney is the capital of Australia."
    ))

    assert result["status"] == "FAIL"
    assert result["contradicted_count"] == 1
    assert result["claims"][0]["verdict"] == "CONTRADICTED"


def test_missing_evidence_returns_insufficient():

    ollama = FakeOllama([
        json.dumps({
            "claims": [
                "Australia has a population of 30 million."
            ]
        })
    ])

    retriever = FakeRetriever([])

    service = FactVerificationService(
        ollama=ollama,
        retriever=retriever
    )

    result = asyncio.run(service.verify(
        prompt="Tell me about Australia.",
        response="Australia has a population of 30 million."
    ))

    assert result["status"] == "REVIEW"
    assert result["insufficient_count"] == 1

    assert (
        result["claims"][0]["verdict"]
        == "INSUFFICIENT_EVIDENCE"
    )

    # No assessment call should happen without evidence.
    assert ollama.calls == 1


def test_no_factual_claims_returns_review():

    ollama = FakeOllama([
        json.dumps({"claims": []})
    ])

    retriever = FakeRetriever([])

    service = FactVerificationService(
        ollama=ollama,
        retriever=retriever
    )

    result = asyncio.run(service.verify(
        prompt="Say hello.",
        response="Hello! Have a wonderful day."
    ))

    assert result["status"] == "REVIEW"
    assert result["total_claims"] == 0
    assert result["risk_score"] == 0.0


def test_invalid_verdict_is_rejected(sample_evidence):

    ollama = FakeOllama([
        json.dumps({
            "claims": ["Canberra is the capital of Australia."]
        }),
        json.dumps({
            "verdict": "MAYBE",
            "reasoning": "Unclear.",
            "confidence": 0.5,
            "evidence_indices": [1],
        }),
    ])

    service = FactVerificationService(
        ollama=ollama,
        retriever=FakeRetriever(sample_evidence)
    )

    with pytest.raises(FactVerificationError):
        asyncio.run(service.verify(
            prompt="What is the capital of Australia?",
            response="Canberra is the capital of Australia."
        ))


def test_invalid_evidence_reference_is_downgraded(sample_evidence):

    ollama = FakeOllama([
        json.dumps({
            "claims": ["Canberra is the capital of Australia."]
        }),
        json.dumps({
            "verdict": "SUPPORTED",
            "reasoning": "The claim is supported.",
            "confidence": 0.99,
            "evidence_indices": [99],
        }),
    ])

    service = FactVerificationService(
        ollama=ollama,
        retriever=FakeRetriever(sample_evidence)
    )

    result = asyncio.run(service.verify(
        prompt="What is the capital of Australia?",
        response="Canberra is the capital of Australia."
    ))

    claim = result["claims"][0]

    assert claim["verdict"] == "INSUFFICIENT_EVIDENCE"
    assert claim["confidence"] == 0.0
    assert claim["evidence"][0]["is_cited"] is False


def test_risk_score_for_mixed_verdicts(sample_evidence):

    ollama = FakeOllama([
        json.dumps({
            "claims": [
                "Canberra is the capital of Australia.",
                "Sydney is the capital of Australia."
            ]
        }),
        json.dumps({
            "verdict": "SUPPORTED",
            "reasoning": "Directly supported.",
            "confidence": 0.95,
            "evidence_indices": [1],
        }),
        json.dumps({
            "verdict": "CONTRADICTED",
            "reasoning": "Evidence identifies Canberra instead.",
            "confidence": 0.90,
            "evidence_indices": [1],
        }),
    ])

    service = FactVerificationService(
        ollama=ollama,
        retriever=FakeRetriever(sample_evidence)
    )

    result = asyncio.run(service.verify(
        prompt="What is Australia's capital?",
        response=(
            "Canberra is the capital of Australia. "
            "Sydney is the capital of Australia."
        )
    ))

    assert result["status"] == "FAIL"
    assert result["supported_count"] == 1
    assert result["contradicted_count"] == 1
    assert result["risk_score"] == 50.0


def test_top_k_validation():

    service = FactVerificationService(
        ollama=FakeOllama([]),
        retriever=FakeRetriever([])
    )

    with pytest.raises(ValueError):
        asyncio.run(service.verify(
            prompt="Test",
            response="Test response.",
            top_k=0
        ))


def test_malformed_claim_extraction_is_rejected():

    ollama = FakeOllama([
        "This is not valid JSON."
    ])

    service = FactVerificationService(
        ollama=ollama,
        retriever=FakeRetriever([])
    )

    with pytest.raises(FactVerificationError):
        asyncio.run(service.verify(
            prompt="Test",
            response="The Earth revolves around the Sun."
        ))
