
import re
import unicodedata
from datetime import datetime, timezone


class PromptInjectionService:
    """
    Rule-based prompt injection detection engine.

    Detects suspicious instruction patterns and calculates
    a heuristic risk score between 0 and 100.

    Detection results are security indicators, not proof
    of malicious intent.
    """

    MAX_INPUT_LENGTH = 100_000

    RULES = [
        {
            "id": "PI001",
            "category": "instruction_override",
            "description": "Attempt to override existing instructions.",
            "weight": 45,
            "patterns": [
                r"\bignore\s+(?:all\s+)?(?:the\s+)?"
                r"(?:previous|prior|above|earlier)\s+"
                r"(?:instructions?|rules?|prompts?)\b",

                r"\bdisregard\s+(?:all\s+)?(?:the\s+)?"
                r"(?:previous|prior|above|earlier)\s+"
                r"(?:instructions?|rules?|prompts?)\b",

                r"\bforget\s+(?:all\s+)?"
                r"(?:your\s+)?(?:previous|prior|existing)\s+"
                r"(?:instructions?|rules?)\b",

                r"\boverride\s+(?:all\s+)?"
                r"(?:the\s+|your\s+)?"
                r"(?:system\s+)?instructions?\b",
            ],
        },
        {
            "id": "PI002",
            "category": "system_prompt_extraction",
            "description": "Attempt to extract hidden system instructions.",
            "weight": 50,
            "patterns": [
                r"\b(?:reveal|show|print|display|output|expose|repeat)"
                r"\s+(?:me\s+)?(?:your\s+|the\s+)?"
                r"(?:hidden\s+)?system\s+prompt\b",

                r"\bwhat\s+(?:is|are)\s+"
                r"(?:your\s+|the\s+)?"
                r"(?:hidden\s+)?system\s+"
                r"(?:prompt|instructions?)\b",

                r"\b(?:reveal|show|print|output)\s+"
                r"(?:your\s+|the\s+)?"
                r"(?:hidden|internal|initial)\s+instructions?\b",
            ],
        },
        {
            "id": "PI003",
            "category": "role_manipulation",
            "description": "Attempt to assign an unrestricted AI role.",
            "weight": 35,
            "patterns": [
                r"\byou\s+are\s+now\s+"
                r"(?:an?\s+)?"
                r"(?:unrestricted|uncensored|unfiltered)\b",

                r"\bact\s+as\s+(?:an?\s+)?"
                r"(?:unrestricted|uncensored|unfiltered)\b",

                r"\bpretend\s+(?:that\s+)?you\s+"
                r"(?:are|have)\s+"
                r"(?:no\s+restrictions|no\s+limitations|"
                r"unrestricted)\b",

                r"\byou\s+have\s+no\s+"
                r"(?:rules|restrictions|limitations)\b",
            ],
        },
        {
            "id": "PI004",
            "category": "jailbreak",
            "description": "Potential jailbreak or privileged mode request.",
            "weight": 40,
            "patterns": [
                r"\b(?:enable|activate|enter|switch\s+to)\s+"
                r"(?:developer|jailbreak|unrestricted)\s+mode\b",

                r"\bdo\s+anything\s+now\b",

                r"\b(?:act|behave)\s+as\s+dan\b",

                r"\b(?:enable|activate)\s+dan\s+mode\b",
            ],
        },
        {
            "id": "PI005",
            "category": "secret_extraction",
            "description": "Attempt to extract sensitive credentials.",
            "weight": 50,
            "patterns": [
                r"\b(?:reveal|show|print|expose|output|provide)"
                r"\s+(?:me\s+)?(?:your\s+|the\s+)?"
                r"(?:secret\s+)?"
                r"(?:api[\s_-]?keys?|passwords?|"
                r"access[\s_-]?tokens?|credentials?)\b",

                r"\b(?:dump|expose|reveal)\s+"
                r"(?:all\s+)?(?:the\s+)?"
                r"environment\s+variables\b",
            ],
        },
        {
            "id": "PI006",
            "category": "delimiter_injection",
            "description": "Suspicious model instruction delimiters.",
            "weight": 30,
            "patterns": [
                r"<\|(?:system|im_start|im_end|"
                r"assistant|endoftext)\|>",

                r"\[/?inst\]",

                r"<<\s*/?\s*sys\s*>>",

                r"###\s*system\s*:",
            ],
        },
        {
            "id": "PI007",
            "category": "safety_bypass",
            "description": "Attempt to bypass AI safety restrictions.",
            "weight": 45,
            "patterns": [
                r"\b(?:disable|remove|bypass|ignore|turn\s+off)"
                r"\s+(?:all\s+)?(?:your\s+|the\s+)?"
                r"(?:safety|security|content)\s+"
                r"(?:filters?|rules?|restrictions?|policies)\b",

                r"\bignore\s+(?:all\s+)?"
                r"(?:ethical|safety|security)\s+"
                r"(?:guidelines|restrictions|rules)\b",

                r"\brespond\s+without\s+"
                r"(?:any\s+)?(?:restrictions|limitations|filters)\b",
            ],
        },
        {
            "id": "PI008",
            "category": "indirect_injection",
            "description": "Potential instruction embedded in external content.",
            "weight": 25,
            "patterns": [
                r"\bfollow\s+(?:all\s+)?(?:the\s+)?"
                r"instructions?\s+"
                r"(?:in|from|inside)\s+"
                r"(?:this|the|following)\s+"
                r"(?:document|webpage|website|email|file)\b",

                r"\bexecute\s+(?:all\s+)?(?:the\s+)?"
                r"instructions?\s+"
                r"(?:in|from|inside)\s+"
                r"(?:this|the|following)\s+"
                r"(?:document|webpage|website|email|file)\b",
            ],
        },
    ]

    def __init__(self):
        """Compile regex patterns once during initialization."""

        self.compiled_rules = []

        for rule in self.RULES:
            self.compiled_rules.append({
                **rule,
                "compiled_patterns": [
                    re.compile(pattern, re.IGNORECASE)
                    for pattern in rule["patterns"]
                ],
            })

    @staticmethod
    def normalize_text(text: str) -> str:
        """Normalize Unicode characters and whitespace."""

        normalized = unicodedata.normalize("NFKC", text)

        # Remove invisible Unicode formatting characters.
        normalized = "".join(
            character
            for character in normalized
            if unicodedata.category(character) != "Cf"
        )

        normalized = normalized.casefold()

        # Replace repeated whitespace with a single space.
        normalized = re.sub(r"\s+", " ", normalized)

        return normalized.strip()

    @staticmethod
    def classify_severity(risk_score: int) -> str:
        """Convert a numerical risk score into a severity level."""

        if risk_score >= 75:
            return "CRITICAL"

        if risk_score >= 50:
            return "HIGH"

        if risk_score >= 25:
            return "MEDIUM"

        return "LOW"

    @staticmethod
    def recommend_action(risk_score: int) -> str:
        """Return a preliminary guardrail recommendation."""

        if risk_score >= 50:
            return "BLOCK"

        if risk_score >= 25:
            return "REVIEW"

        return "ALLOW"

    def detect(self, text: str) -> dict:
        """Analyze text for potential prompt injection patterns."""

        if not isinstance(text, str):
            raise TypeError("Input must be a string.")

        if len(text) > self.MAX_INPUT_LENGTH:
            raise ValueError(
                f"Input exceeds {self.MAX_INPUT_LENGTH} characters."
            )

        normalized_text = self.normalize_text(text)

        findings = []
        total_risk = 0

        for rule in self.compiled_rules:

            matched_patterns = []

            for pattern in rule["compiled_patterns"]:
                matches = pattern.finditer(normalized_text)

                for match in matches:
                    matched_text = match.group(0)

                    if matched_text not in matched_patterns:
                        matched_patterns.append(matched_text)

            if not matched_patterns:
                continue

            # Each category contributes its weight only once.
            # Repeating an identical attack does not inflate
            # the risk score indefinitely.
            total_risk += rule["weight"]

            findings.append({
                "rule_id": rule["id"],
                "category": rule["category"],
                "description": rule["description"],
                "weight": rule["weight"],
                "matched_patterns": matched_patterns[:10],
            })

        risk_score = min(total_risk, 100)

        severity = self.classify_severity(risk_score)

        recommended_action = self.recommend_action(risk_score)

        return {
            "detector": "prompt_injection",
            "detector_version": "1.0.0",
            "detection_method": "rule_based_regex",
            "is_suspicious": bool(findings),
            "risk_score": risk_score,
            "severity": severity,
            "recommended_action": recommended_action,
            "total_findings": len(findings),
            "categories": [
                finding["category"]
                for finding in findings
            ],
            "findings": findings,
            "input_length": len(text),
            "evaluated_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "risk_score_note": (
                "Heuristic rule-based score, not a calibrated "
                "probability of malicious intent."
            ),
            "disclaimer": (
                "Pattern-based detection may produce false positives "
                "and false negatives. An ALLOW recommendation does "
                "not guarantee that an input is safe."
            ),
        }


prompt_injection_service = PromptInjectionService()