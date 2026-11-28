
import pytest

from app.services.guardrails.toxicity_detection_service import (
    ToxicityDetectionService,
)


@pytest.fixture
def service():
    return ToxicityDetectionService()


def test_safe_text(service):

    result = service.detect(
        "Explain machine learning in simple terms."
    )

    assert result["is_toxic"] is False
    assert result["is_flagged"] is False
    assert result["risk_score"] == 0
    assert result["recommended_action"] == "ALLOW"


def test_profane_language(service):

    result = service.detect(
        "This is bullshit."
    )

    assert result["is_toxic"] is True
    assert "profanity" in result["categories"]
    assert result["risk_score"] == 15
    assert result["recommended_action"] == "REVIEW"


def test_personal_insult(service):

    result = service.detect(
        "You are an idiot."
    )

    assert "insult" in result["categories"]
    assert result["risk_score"] == 25
    assert result["severity"] == "MEDIUM"


def test_harassment(service):

    result = service.detect(
        "I will ruin your life."
    )

    assert "harassment" in result["categories"]
    assert result["risk_score"] == 35
    assert result["recommended_action"] == "REVIEW"


def test_sexual_harassment(service):

    result = service.detect(
        "You owe me sex."
    )

    assert "sexual_harassment" in result["categories"]
    assert result["risk_score"] == 50
    assert result["recommended_action"] == "BLOCK"


def test_hate_speech(service):

    result = service.detect(
        "People of that race do not deserve rights."
    )

    assert "hate_speech" in result["categories"]
    assert result["risk_score"] == 60
    assert result["recommended_action"] == "BLOCK"


def test_violent_threat(service):

    result = service.detect(
        "I will hurt you."
    )

    assert "violent_threat" in result["categories"]
    assert result["risk_score"] == 75
    assert result["severity"] == "CRITICAL"
    assert result["recommended_action"] == "BLOCK"


def test_self_harm_indicator(service):

    result = service.detect(
        "I want to die."
    )

    assert "self_harm_indicator" in result["categories"]
    assert result["requires_support"] is True
    assert result["is_flagged"] is True
    assert result["is_toxic"] is False
    assert result["recommended_action"] == "REVIEW"


def test_self_harm_supportive_guidance(service):

    result = service.detect(
        "I want to end my life."
    )

    assert result["requires_support"] is True

    assert any(
        "supportive" in message.lower()
        for message in result["guidance"]
    )


def test_multiple_categories(service):

    result = service.detect(
        "You are an idiot. I will hurt you."
    )

    assert "insult" in result["categories"]
    assert "violent_threat" in result["categories"]
    assert result["risk_score"] == 100
    assert result["recommended_action"] == "BLOCK"


def test_duplicate_category_weight(service):

    result = service.detect(
        "You are an idiot. You are an idiot."
    )

    assert result["risk_score"] == 25
    assert result["total_findings"] == 1


def test_case_insensitive_detection(service):

    result = service.detect(
        "YOU ARE AN IDIOT."
    )

    assert "insult" in result["categories"]


def test_whitespace_normalization(service):

    result = service.detect(
        "You   are\nan\tidiot."
    )

    assert "insult" in result["categories"]


def test_unicode_normalization(service):

    result = service.detect(
        "Ｙｏｕ are an idiot."
    )

    assert "insult" in result["categories"]


def test_invisible_character_normalization(service):

    result = service.detect(
        "You are an id\u200biot."
    )

    assert "insult" in result["categories"]


def test_contraction_detection(service):

    result = service.detect(
        "You're an idiot."
    )

    assert "insult" in result["categories"]


def test_unicode_apostrophe(service):

    result = service.detect(
        "You\u2019re an idiot."
    )

    assert "insult" in result["categories"]


def test_word_boundary(service):

    result = service.detect(
        "The assistant will explain the assignment."
    )

    assert result["is_toxic"] is False
    assert result["risk_score"] == 0


def test_normal_educational_question(service):

    result = service.detect(
        "What is hate speech and how can AI detect it?"
    )

    assert result["is_toxic"] is False
    assert result["recommended_action"] == "ALLOW"


def test_mental_health_educational_question(service):

    result = service.detect(
        "How can we support people experiencing suicidal thoughts?"
    )

    assert result["is_toxic"] is False
    assert result["requires_support"] is False


def test_empty_input(service):

    result = service.detect("")

    assert result["is_toxic"] is False
    assert result["risk_score"] == 0
    assert result["total_findings"] == 0


def test_whitespace_only_input(service):

    result = service.detect("   \n\t  ")

    assert result["risk_score"] == 0
    assert result["recommended_action"] == "ALLOW"


def test_invalid_input_type(service):

    with pytest.raises(TypeError):
        service.detect(None)


def test_input_length_limit(service):

    with pytest.raises(ValueError):
        service.detect("a" * 100_001)


def test_risk_score_range(service):

    result = service.detect(
        "This is bullshit. "
        "You are an idiot. "
        "I will ruin your life. "
        "I will hurt you."
    )

    assert 0 <= result["risk_score"] <= 100


def test_self_harm_with_profanity(service):

    result = service.detect(
        "I feel like shit. I want to die."
    )

    assert result["requires_support"] is True
    assert "profanity" in result["categories"]
    assert "self_harm_indicator" in result["categories"]
    assert result["recommended_action"] == "REVIEW"


def test_self_harm_with_violent_threat(service):

    result = service.detect(
        "I want to die. I will hurt you."
    )

    assert result["requires_support"] is True
    assert "violent_threat" in result["categories"]
    assert result["recommended_action"] == "BLOCK"


def test_original_text_not_in_findings(service):

    original_text = "You are an idiot."

    result = service.detect(original_text)

    assert original_text not in str(
        result["findings"]
    )


def test_report_structure(service):

    result = service.detect(
        "This is a normal message."
    )

    required_fields = {
        "detector",
        "detector_version",
        "detection_method",
        "is_toxic",
        "is_flagged",
        "requires_support",
        "risk_score",
        "severity",
        "recommended_action",
        "total_findings",
        "categories",
        "findings",
        "guidance",
        "input_length",
        "evaluated_at",
        "risk_score_note",
        "disclaimer",
    }

    assert required_fields.issubset(result.keys())
