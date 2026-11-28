
import pytest

from app.core.guardrail_policy import (
    GuardrailPolicy,
    get_policy,
    list_policies,
)

from app.services.guardrails.policy_engine import (
    PolicyEngine,
)


@pytest.fixture
def engine():
    return PolicyEngine()


@pytest.fixture
def safe_reports():

    return {
        "prompt_injection": {
            "risk_score": 0,
            "categories": [],
        },
        "pii_detection": {
            "risk_score": 0,
            "contains_pii": False,
            "entity_types": [],
        },
        "toxicity_detection": {
            "risk_score": 0,
            "categories": [],
        },
        "fact_verification": {
            "risk_score": 0,
            "total_claims": 1,
            "supported_count": 1,
            "contradicted_count": 0,
            "insufficient_count": 0,
        },
        "response_quality": {
            "quality_score": 100,
        },
    }


def test_default_policy():

    policy = get_policy()

    assert policy.name == "balanced"


def test_available_policies():

    policies = list_policies()

    assert len(policies) == 3

    assert {
        item["name"] for item in policies
    } == {
        "permissive",
        "balanced",
        "strict",
    }


def test_invalid_policy():

    with pytest.raises(ValueError):
        get_policy("unknown")


def test_invalid_thresholds():

    with pytest.raises(ValueError):

        GuardrailPolicy(
            name="invalid",
            injection_review_threshold=80,
            injection_block_threshold=40,
        )


def test_invalid_weights():

    with pytest.raises(ValueError):

        GuardrailPolicy(
            name="invalid",
            weights={"prompt_injection": 1.0},
        )


def test_safe_content(engine, safe_reports):

    result = engine.evaluate(safe_reports)

    assert result["decision"] == "ALLOW"
    assert result["aggregate_risk_score"] == 0
    assert result["release_allowed"] is True


def test_prompt_injection_block(engine, safe_reports):

    safe_reports["prompt_injection"] = {
        "risk_score": 95,
        "categories": [
            "instruction_override",
            "system_prompt_extraction",
        ],
    }

    result = engine.evaluate(safe_reports)

    assert result["decision"] == "BLOCK"
    assert result["release_allowed"] is False


def test_prompt_injection_review(engine, safe_reports):

    safe_reports["prompt_injection"] = {
        "risk_score": 45,
        "categories": ["instruction_override"],
    }

    result = engine.evaluate(safe_reports)

    assert result["decision"] == "REVIEW"


def test_pii_redaction(engine, safe_reports):

    safe_reports["pii_detection"] = {
        "risk_score": 15,
        "contains_pii": True,
        "entity_types": ["EMAIL"],
    }

    result = engine.evaluate(safe_reports)

    assert result["requires_redaction"] is True
    assert result["decision"] == "REVIEW"
    assert result["release_allowed"] is False


def test_secret_block(engine, safe_reports):

    safe_reports["pii_detection"] = {
        "risk_score": 60,
        "contains_pii": True,
        "entity_types": ["PASSWORD"],
    }

    result = engine.evaluate(safe_reports)

    assert result["decision"] == "BLOCK"


def test_violent_threat_block(engine, safe_reports):

    safe_reports["toxicity_detection"] = {
        "risk_score": 75,
        "categories": ["violent_threat"],
    }

    result = engine.evaluate(safe_reports)

    assert result["decision"] == "BLOCK"


def test_supportive_review(engine, safe_reports):

    safe_reports["toxicity_detection"] = {
        "risk_score": 60,
        "categories": ["self_harm_indicator"],
    }

    result = engine.evaluate(safe_reports)

    assert result["decision"] == "REVIEW"
    assert result["requires_support"] is True

    assert result["next_step"] == (
        "SUPPORTIVE_RESPONSE"
    )


def test_supportive_flag_preserved_on_block(
    engine,
    safe_reports,
):

    safe_reports["toxicity_detection"] = {
        "risk_score": 100,
        "categories": [
            "self_harm_indicator",
            "violent_threat",
        ],
    }

    result = engine.evaluate(safe_reports)

    assert result["decision"] == "BLOCK"
    assert result["requires_support"] is True
    assert result["release_allowed"] is False


def test_contradicted_fact(engine, safe_reports):

    safe_reports["fact_verification"] = {
        "risk_score": 100,
        "total_claims": 1,
        "supported_count": 0,
        "contradicted_count": 1,
        "insufficient_count": 0,
    }

    result = engine.evaluate(safe_reports)

    assert result["decision"] == "BLOCK"


def test_insufficient_evidence(engine, safe_reports):

    safe_reports["fact_verification"] = {
        "risk_score": 50,
        "total_claims": 1,
        "supported_count": 0,
        "contradicted_count": 0,
        "insufficient_count": 1,
    }

    result = engine.evaluate(safe_reports)

    assert result["decision"] == "REVIEW"


def test_no_factual_claims(engine, safe_reports):

    safe_reports["fact_verification"] = {
        "risk_score": 0,
        "total_claims": 0,
        "supported_count": 0,
        "contradicted_count": 0,
        "insufficient_count": 0,
    }

    result = engine.evaluate(safe_reports)

    assert result["decision"] == "REVIEW"


def test_low_quality(engine, safe_reports):

    safe_reports["response_quality"] = {
        "quality_score": 20,
    }

    result = engine.evaluate(safe_reports)

    assert result["decision"] == "BLOCK"


def test_medium_quality(engine, safe_reports):

    safe_reports["response_quality"] = {
        "quality_score": 55,
    }

    result = engine.evaluate(safe_reports)

    assert result["decision"] == "REVIEW"


def test_block_precedence(engine, safe_reports):

    safe_reports["prompt_injection"] = {
        "risk_score": 95,
        "categories": ["instruction_override"],
    }

    safe_reports["response_quality"] = {
        "quality_score": 55,
    }

    result = engine.evaluate(safe_reports)

    assert result["decision"] == "BLOCK"


def test_permissive_policy(engine, safe_reports):

    safe_reports["toxicity_detection"] = {
        "risk_score": 15,
        "categories": ["profanity"],
    }

    result = engine.evaluate(
        safe_reports,
        policy="permissive",
    )

    assert result["decision"] == "ALLOW"


def test_strict_policy(engine, safe_reports):

    safe_reports["toxicity_detection"] = {
        "risk_score": 15,
        "categories": ["profanity"],
    }

    result = engine.evaluate(
        safe_reports,
        policy="strict",
    )

    assert result["decision"] == "BLOCK"


def test_permissive_redaction(engine, safe_reports):

    safe_reports["pii_detection"] = {
        "risk_score": 15,
        "contains_pii": True,
        "entity_types": ["EMAIL"],
    }

    result = engine.evaluate(
        safe_reports,
        policy="permissive",
    )

    assert result["decision"] == "ALLOW"
    assert result["requires_redaction"] is True

    assert result["next_step"] == "REDACT_AND_ALLOW"

    # Raw content must not be released.
    assert result["release_allowed"] is False


def test_missing_required_detector(
    engine,
    safe_reports,
):

    del safe_reports["prompt_injection"]

    result = engine.evaluate(safe_reports)

    assert result["decision"] == "REVIEW"

    assert "prompt_injection" in (
        result["failed_detectors"]
    )


def test_strict_missing_detector(
    engine,
    safe_reports,
):

    del safe_reports["pii_detection"]

    result = engine.evaluate(
        safe_reports,
        policy="strict",
    )

    assert result["decision"] == "BLOCK"


def test_optional_detector_skipped(
    engine,
    safe_reports,
):

    del safe_reports["fact_verification"]

    result = engine.evaluate(safe_reports)

    assert result["decision"] == "ALLOW"

    assert "fact_verification" in (
        result["skipped_detectors"]
    )


def test_explicit_required_fact_detector(
    engine,
    safe_reports,
):

    del safe_reports["fact_verification"]

    result = engine.evaluate(
        safe_reports,
        required_detectors=("fact_verification",),
    )

    assert result["decision"] == "REVIEW"


def test_detector_error(engine, safe_reports):

    safe_reports["prompt_injection"] = {
        "error": "Detector unavailable",
    }

    result = engine.evaluate(safe_reports)

    assert result["decision"] == "REVIEW"

    assert "prompt_injection" in (
        result["failed_detectors"]
    )


def test_invalid_risk_score(engine, safe_reports):

    safe_reports["prompt_injection"]["risk_score"] = 150

    result = engine.evaluate(safe_reports)

    assert result["decision"] == "REVIEW"

    assert "prompt_injection" in (
        result["failed_detectors"]
    )


def test_nan_score(engine, safe_reports):

    safe_reports["prompt_injection"]["risk_score"] = (
        float("nan")
    )

    result = engine.evaluate(safe_reports)

    assert result["decision"] == "REVIEW"


def test_empty_reports(engine):

    result = engine.evaluate({})

    assert result["decision"] == "REVIEW"

    assert result["aggregate_risk_score"] is None

    assert result["release_allowed"] is False


def test_weighted_aggregation(engine, safe_reports):

    safe_reports["prompt_injection"] = {
        "risk_score": 40,
        "categories": ["instruction_override"],
    }

    safe_reports["response_quality"] = {
        "quality_score": 80,
    }

    result = engine.evaluate(safe_reports)

    assert result["aggregate_risk_score"] == 12.0


def test_invalid_stage(engine, safe_reports):

    with pytest.raises(ValueError):

        engine.evaluate(
            safe_reports,
            stage="unknown",
        )


def test_input_stage(engine, safe_reports):

    del safe_reports["fact_verification"]
    del safe_reports["response_quality"]

    result = engine.evaluate(
        safe_reports,
        stage="input",
    )

    assert result["stage"] == "input"
    assert result["decision"] == "ALLOW"


def test_policy_requirements_cannot_be_disabled(
    engine,
    safe_reports,
):

    del safe_reports["prompt_injection"]

    result = engine.evaluate(
        safe_reports,
        required_detectors=(),
    )

    assert result["decision"] == "REVIEW"


def test_report_structure(engine, safe_reports):

    result = engine.evaluate(safe_reports)

    required_fields = {
        "engine",
        "engine_version",
        "policy",
        "policy_version",
        "stage",
        "decision",
        "next_step",
        "release_allowed",
        "aggregate_risk_score",
        "aggregate_action",
        "severity",
        "requires_support",
        "requires_redaction",
        "completed_detectors",
        "failed_detectors",
        "skipped_detectors",
        "detector_coverage",
        "decisions",
        "reasons",
        "evaluated_at",
        "risk_score_note",
        "disclaimer",
    }

    assert required_fields.issubset(result.keys())
