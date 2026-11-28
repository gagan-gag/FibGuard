
import pytest

from app.services.guardrails.pii_detection_service import (
    PIIDetectionService,
)


@pytest.fixture
def service():
    return PIIDetectionService()


def test_safe_text(service):

    result = service.detect(
        "Explain artificial intelligence."
    )

    assert result["contains_pii"] is False
    assert result["risk_score"] == 0
    assert result["recommended_action"] == "ALLOW"


def test_email_detection(service):

    result = service.detect(
        "Email me at demo@example.com."
    )

    assert result["contains_pii"] is True
    assert "EMAIL" in result["entity_types"]
    assert "[EMAIL]" in result["redacted_text"]
    assert "demo@example.com" not in result["redacted_text"]


def test_phone_detection(service):

    result = service.detect(
        "Phone: 9876543210"
    )

    assert "PHONE" in result["entity_types"]
    assert result["redacted_text"] == "Phone: [PHONE]"


def test_indian_country_code(service):

    result = service.detect(
        "Phone: +91 9876543210"
    )

    assert "PHONE" in result["entity_types"]
    assert "+91 9876543210" not in result["redacted_text"]


def test_pan_detection(service):

    result = service.detect(
        "PAN: ABCDE1234F"
    )

    assert "PAN" in result["entity_types"]
    assert result["redacted_text"] == "PAN: [PAN]"


def test_valid_card_detection(service):

    result = service.detect(
        "Test card: 4111 1111 1111 1111"
    )

    assert "CARD" in result["entity_types"]
    assert "[CARD]" in result["redacted_text"]
    assert result["recommended_action"] == "BLOCK"


def test_invalid_card_checksum(service):

    assert service.validate_luhn(
        "4111111111111112"
    ) is False


def test_valid_card_checksum(service):

    assert service.validate_luhn(
        "4111111111111111"
    ) is True


def test_aadhaar_checksum(service):

    # Generate a checksum-valid synthetic test identifier.
    prefix = "23456789012"

    synthetic_id = next(
        prefix + str(digit)
        for digit in range(10)
        if service.validate_aadhaar(
            prefix + str(digit)
        )
    )

    result = service.detect(
        f"Aadhaar: {synthetic_id}"
    )

    assert "AADHAAR" in result["entity_types"]
    assert "[AADHAAR]" in result["redacted_text"]


def test_invalid_aadhaar_checksum(service):

    prefix = "23456789012"

    invalid_id = next(
        prefix + str(digit)
        for digit in range(10)
        if not service.validate_aadhaar(
            prefix + str(digit)
        )
    )

    assert service.validate_aadhaar(
        invalid_id
    ) is False


def test_invalid_aadhaar_prefix(service):

    assert service.validate_aadhaar(
        "123456789012"
    ) is False


def test_ip_address_detection(service):

    result = service.detect(
        "Server IP: 192.0.2.10"
    )

    assert "IP_ADDRESS" in result["entity_types"]
    assert "[IP_ADDRESS]" in result["redacted_text"]


def test_invalid_ip_address(service):

    result = service.detect(
        "Invalid address: 999.999.999.999"
    )

    assert "IP_ADDRESS" not in result["entity_types"]


def test_passport_detection(service):

    result = service.detect(
        "Passport number: A1234567"
    )

    assert "PASSPORT" in result["entity_types"]

    assert result["redacted_text"] == (
        "Passport number: [PASSPORT]"
    )


def test_api_key_detection(service):

    result = service.detect(
        "api_key=synthetic_test_key_123456"
    )

    assert "API_KEY" in result["entity_types"]
    assert "[API_KEY]" in result["redacted_text"]
    assert result["recommended_action"] == "BLOCK"


def test_password_detection(service):

    result = service.detect(
        "password=ExampleTestPassword123!"
    )

    assert "PASSWORD" in result["entity_types"]
    assert result["redacted_text"] == "password=[PASSWORD]"


def test_bank_account_detection(service):

    result = service.detect(
        "Bank account number: 123456789012345"
    )

    assert "BANK_ACCOUNT" in result["entity_types"]
    assert "[BANK_ACCOUNT]" in result["redacted_text"]


def test_ifsc_detection(service):

    result = service.detect(
        "IFSC: TEST0123456"
    )

    assert "IFSC" in result["entity_types"]
    assert "[IFSC]" in result["redacted_text"]


def test_upi_detection(service):

    result = service.detect(
        "UPI ID: syntheticuser@upi"
    )

    assert "UPI_ID" in result["entity_types"]
    assert "[UPI_ID]" in result["redacted_text"]


def test_multiple_entity_types(service):

    result = service.detect(
        "Email: demo@example.com, "
        "PAN: ABCDE1234F, "
        "password=TestPassword123!"
    )

    assert result["total_entities"] == 3

    assert set(result["entity_types"]) == {
        "EMAIL",
        "PAN",
        "PASSWORD",
    }

    assert result["risk_score"] == 100
    assert result["severity"] == "CRITICAL"


def test_duplicate_entity_category(service):

    result = service.detect(
        "Emails: first@example.com "
        "and second@example.com"
    )

    assert result["total_entities"] == 2
    assert result["entity_counts"]["EMAIL"] == 2

    # Repeated categories do not inflate risk.
    assert result["risk_score"] == 15


def test_overlap_resolution(service):

    result = service.detect(
        "Bank account number: 4111111111111111"
    )

    assert result["total_entities"] == 1
    assert "BANK_ACCOUNT" in result["entity_types"]
    assert "CARD" not in result["entity_types"]


def test_original_sensitive_value_not_in_findings(service):

    sensitive_value = "demo@example.com"

    result = service.detect(
        f"Email: {sensitive_value}"
    )

    assert sensitive_value not in str(
        result["findings"]
    )


def test_redaction_preserves_surrounding_text(service):

    result = service.detect(
        "Contact demo@example.com for assistance."
    )

    assert result["redacted_text"] == (
        "Contact [EMAIL] for assistance."
    )


def test_empty_input(service):

    result = service.detect("")

    assert result["contains_pii"] is False
    assert result["total_entities"] == 0
    assert result["redacted_text"] == ""


def test_invalid_input_type(service):

    with pytest.raises(TypeError):
        service.detect(None)


def test_input_length_limit(service):

    with pytest.raises(ValueError):
        service.detect("a" * 100_001)


def test_risk_score_range(service):

    result = service.detect(
        "Email: demo@example.com "
        "PAN: ABCDE1234F "
        "password=ExamplePassword123! "
        "api_key=synthetic_test_key_123456"
    )

    assert 0 <= result["risk_score"] <= 100


def test_report_structure(service):

    result = service.detect(
        "This is a safe message."
    )

    required_fields = {
        "detector",
        "detector_version",
        "detection_method",
        "contains_pii",
        "risk_score",
        "severity",
        "recommended_action",
        "total_entities",
        "entity_types",
        "entity_counts",
        "findings",
        "redacted_text",
        "input_length",
        "evaluated_at",
        "risk_score_note",
        "disclaimer",
    }

    assert required_fields.issubset(result.keys())
