
import re
import ipaddress
from datetime import datetime, timezone


class PIIDetectionService:
    """
    Detects and redacts personally identifiable information
    and sensitive credentials.

    Uses regular expressions, checksum validation,
    contextual matching and span-based redaction.
    """

    MAX_INPUT_LENGTH = 100_000

    RULES = [
        {
            "type": "EMAIL",
            "weight": 15,
            "priority": 50,
            "pattern": (
                r"\b[A-Za-z0-9._%+-]+@"
                r"[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
            ),
        },
        {
            "type": "PHONE",
            "weight": 20,
            "priority": 30,
            "pattern": (
                r"(?<!\w)(?:\+91[\s-]?)?"
                r"[6-9]\d{4}[\s-]?\d{5}(?!\w)"
            ),
        },
        {
            "type": "AADHAAR",
            "weight": 45,
            "priority": 80,
            "pattern": (
                r"(?<!\d)[2-9]\d{3}[\s-]?"
                r"\d{4}[\s-]?\d{4}(?!\d)"
            ),
        },
        {
            "type": "PAN",
            "weight": 35,
            "priority": 70,
            "pattern": r"\b[A-Z]{5}\d{4}[A-Z]\b",
        },
        {
            "type": "CARD",
            "weight": 50,
            "priority": 90,
            "pattern": (
                r"(?<!\d)(?:\d[ -]?){12,18}"
                r"\d(?!\d)"
            ),
        },
        {
            "type": "IP_ADDRESS",
            "weight": 10,
            "priority": 40,
            "pattern": (
                r"(?<![\d.])(?:\d{1,3}\.){3}"
                r"\d{1,3}(?![\d.])"
            ),
        },
        {
            "type": "PASSPORT",
            "weight": 35,
            "priority": 70,
            "pattern": (
                r"\bpassport(?:\s+(?:number|no\.?))?"
                r"\s*(?:is|:|=)?\s*"
                r"(?P<value>[A-Z]\d{7})\b"
            ),
        },
        {
            "type": "API_KEY",
            "weight": 60,
            "priority": 100,
            "pattern": (
                r"\b(?:api[\s_-]?key|access[\s_-]?token|"
                r"secret[\s_-]?key)\s*(?:is|:|=)\s*"
                r"[\"']?(?P<value>[A-Za-z0-9_\-./+=]{8,})"
            ),
        },
        {
            "type": "PASSWORD",
            "weight": 60,
            "priority": 100,
            "pattern": (
                r"\b(?:password|passwd|pwd)"
                r"\s*(?:is|:|=)\s*"
                r"[\"']?(?P<value>[^\s\"',;]+)"
            ),
        },
        {
            "type": "BANK_ACCOUNT",
            "weight": 45,
            "priority": 95,
            "pattern": (
                r"\b(?:bank\s+)?account"
                r"(?:\s+(?:number|no\.?))?"
                r"\s*(?:is|:|=)\s*"
                r"(?P<value>\d{9,18})\b"
            ),
        },
        {
            "type": "IFSC",
            "weight": 15,
            "priority": 60,
            "pattern": r"\b[A-Z]{4}0[A-Z0-9]{6}\b",
        },
        {
            "type": "UPI_ID",
            "weight": 25,
            "priority": 60,
            "pattern": (
                r"\b[A-Za-z0-9._-]{2,256}@"
                r"(?:upi|ybl|ibl|axl|paytm|okaxis|"
                r"okhdfcbank|oksbi|okicici|"
                r"apl|waicici|sbi|icici|hdfcbank)\b"
                r"(?![A-Za-z0-9._-])"
            ),
        },
    ]

    VERHOEFF_D = [
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
        [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
        [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
        [4, 0, 1, 2, 3, 9, 5, 6, 7, 8],
        [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
        [6, 5, 9, 8, 7, 1, 0, 4, 3, 2],
        [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
        [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
        [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
    ]

    VERHOEFF_P = [
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
        [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
        [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
        [9, 4, 5, 3, 1, 2, 6, 8, 7, 0],
        [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
        [2, 7, 9, 3, 8, 0, 6, 4, 1, 5],
        [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
    ]

    def __init__(self):
        """Compile detection patterns once."""

        self.compiled_rules = [
            {
                **rule,
                "compiled_pattern": re.compile(
                    rule["pattern"],
                    re.IGNORECASE | re.ASCII,
                ),
            }
            for rule in self.RULES
        ]

    @staticmethod
    def extract_digits(value: str) -> str:
        """Remove separators from numerical identifiers."""

        return re.sub(r"[^0-9]", "", value)

    @classmethod
    def validate_luhn(cls, value: str) -> bool:
        """Validate a payment card using the Luhn algorithm."""

        digits = cls.extract_digits(value)

        if not 13 <= len(digits) <= 19:
            return False

        if len(set(digits)) == 1:
            return False

        total = 0

        for index, character in enumerate(reversed(digits)):
            digit = int(character)

            if index % 2 == 1:
                digit *= 2

                if digit > 9:
                    digit -= 9

            total += digit

        return total % 10 == 0

    @classmethod
    def validate_aadhaar(cls, value: str) -> bool:
        """Validate Aadhaar format and Verhoeff checksum."""

        digits = cls.extract_digits(value)

        if len(digits) != 12:
            return False

        if digits[0] in {"0", "1"}:
            return False

        checksum = 0

        for index, character in enumerate(reversed(digits)):
            checksum = cls.VERHOEFF_D[checksum][
                cls.VERHOEFF_P[index % 8][int(character)]
            ]

        return checksum == 0

    @staticmethod
    def validate_ip(value: str) -> bool:
        """Validate an IPv4 address."""

        try:
            return ipaddress.ip_address(value).version == 4

        except ValueError:
            return False

    @classmethod
    def validate_entity(
        cls,
        entity_type: str,
        value: str,
    ) -> bool:
        """Apply additional validation where appropriate."""

        if entity_type == "CARD":
            return cls.validate_luhn(value)

        if entity_type == "AADHAAR":
            return cls.validate_aadhaar(value)

        if entity_type == "IP_ADDRESS":
            return cls.validate_ip(value)

        return True

    @staticmethod
    def classify_severity(risk_score: int) -> str:

        if risk_score >= 75:
            return "CRITICAL"

        if risk_score >= 50:
            return "HIGH"

        if risk_score >= 25:
            return "MEDIUM"

        return "LOW"

    @staticmethod
    def recommend_action(risk_score: int) -> str:

        if risk_score >= 50:
            return "BLOCK"

        if risk_score > 0:
            return "REVIEW"

        return "ALLOW"

    @staticmethod
    def resolve_overlaps(
        candidates: list[dict],
    ) -> list[dict]:
        """
        Resolve overlapping entity matches.

        Higher-priority matches take precedence.
        """

        ranked = sorted(
            candidates,
            key=lambda item: (
                -item["priority"],
                -(item["end"] - item["start"]),
                item["start"],
            ),
        )

        selected = []

        for candidate in ranked:

            overlaps = any(
                candidate["start"] < existing["end"]
                and candidate["end"] > existing["start"]
                for existing in selected
            )

            if not overlaps:
                selected.append(candidate)

        return sorted(
            selected,
            key=lambda item: item["start"],
        )

    @staticmethod
    def redact_text(
        text: str,
        entities: list[dict],
    ) -> str:
        """Replace sensitive spans without altering other text."""

        redacted = text

        for entity in sorted(
            entities,
            key=lambda item: item["start"],
            reverse=True,
        ):
            replacement = f"[{entity['type']}]"

            redacted = (
                redacted[:entity["start"]]
                + replacement
                + redacted[entity["end"]:]
            )

        return redacted

    def detect(self, text: str) -> dict:
        """Detect sensitive information and return redacted text."""

        if not isinstance(text, str):
            raise TypeError("Input must be a string.")

        if len(text) > self.MAX_INPUT_LENGTH:
            raise ValueError(
                f"Input exceeds {self.MAX_INPUT_LENGTH} characters."
            )

        candidates = []

        for rule in self.compiled_rules:

            for match in rule["compiled_pattern"].finditer(text):

                if "value" in match.groupdict():
                    value = match.group("value")
                    start, end = match.span("value")

                else:
                    value = match.group(0)
                    start, end = match.span()

                if not self.validate_entity(
                    rule["type"],
                    value,
                ):
                    continue

                candidates.append({
                    "type": rule["type"],
                    "start": start,
                    "end": end,
                    "priority": rule["priority"],
                    "weight": rule["weight"],
                })

        entities = self.resolve_overlaps(candidates)

        redacted_text = self.redact_text(
            text,
            entities,
        )

        entity_counts = {}
        category_weights = {}

        for entity in entities:

            entity_type = entity["type"]

            entity_counts[entity_type] = (
                entity_counts.get(entity_type, 0) + 1
            )

            category_weights[entity_type] = entity["weight"]

        # Each entity category contributes its weight once.
        risk_score = min(
            sum(category_weights.values()),
            100,
        )

        findings = [
            {
                "type": entity["type"],
                "start": entity["start"],
                "end": entity["end"],
                "replacement": f"[{entity['type']}]",
                "weight": entity["weight"],
            }
            for entity in entities
        ]

        return {
            "detector": "pii_detection",
            "detector_version": "1.0.0",
            "detection_method": (
                "regex_checksum_contextual"
            ),
            "contains_pii": bool(entities),
            "risk_score": risk_score,
            "severity": self.classify_severity(
                risk_score
            ),
            "recommended_action": self.recommend_action(
                risk_score
            ),
            "total_entities": len(entities),
            "entity_types": sorted(entity_counts.keys()),
            "entity_counts": entity_counts,
            "findings": findings,
            "redacted_text": redacted_text,
            "input_length": len(text),
            "evaluated_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "risk_score_note": (
                "Heuristic category-based risk score. "
                "Not a calibrated probability."
            ),
            "disclaimer": (
                "Pattern-based detection may miss sensitive "
                "information or produce false positives. "
                "Format and checksum validation do not "
                "establish the authenticity or ownership "
                "of an identifier."
            ),
        }


pii_detection_service = PIIDetectionService()