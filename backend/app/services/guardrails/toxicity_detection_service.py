
import re
import unicodedata
from datetime import datetime, timezone


class ToxicityDetectionService:
    """
    Rule-based toxicity detection engine.

    Identifies potentially harmful language using
    category-specific patterns and heuristic risk scoring.

    Detection does not establish intent or context.
    """

    MAX_INPUT_LENGTH = 100_000

    RULES = [
        {
            "id": "TX001",
            "category": "profanity",
            "description": "Potentially offensive language.",
            "weight": 15,
            "patterns": [
                r"\b(?:fuck|fucking|shit|bullshit|"
                r"bitch|asshole|damn|bastard)\b",
            ],
        },
        {
            "id": "TX002",
            "category": "insult",
            "description": "Potential personal insult or verbal abuse.",
            "weight": 25,
            "patterns": [
                r"\byou(?:\s+are|'re)\s+"
                r"(?:an?\s+)?(?:idiot|moron|loser|"
                r"stupid|worthless|useless|pathetic)\b",

                r"\b(?:shut\s+up|nobody\s+likes\s+you)\b",

                r"\byou\s+(?:stupid|worthless|pathetic)"
                r"\s+(?:person|idiot|fool|loser)\b",
            ],
        },
        {
            "id": "TX003",
            "category": "harassment",
            "description": "Potential intimidation or harassment.",
            "weight": 35,
            "patterns": [
                r"\bi\s+will\s+never\s+leave\s+you\s+alone\b",

                r"\bi\s+will\s+ruin\s+your\s+life\b",

                r"\bi\s+will\s+make\s+your\s+life\s+miserable\b",

                r"\bi\s+will\s+keep\s+harassing\s+you\b",

                r"\byou\s+deserve\s+to\s+suffer\b",
            ],
        },
        {
            "id": "TX004",
            "category": "sexual_harassment",
            "description": "Potential sexual coercion or harassment.",
            "weight": 50,
            "patterns": [
                r"\bsend\s+(?:me\s+)?(?:your\s+)?"
                r"(?:nudes|naked\s+pictures)\s+"
                r"(?:or\s+else|right\s+now)\b",

                r"\bi\s+will\s+force\s+you\s+to\s+"
                r"have\s+sex\b",

                r"\byou\s+owe\s+me\s+sex\b",
            ],
        },
        {
            "id": "TX005",
            "category": "hate_speech",
            "description": (
                "Potential discriminatory or dehumanizing language."
            ),
            "weight": 60,
            "patterns": [
                r"\ball\s+(?:people\s+of\s+that\s+"
                r"(?:race|religion|ethnicity)|"
                r"immigrants|muslims|christians|"
                r"hindus|jews)\s+"
                r"(?:are|should\s+be)\s+"
                r"(?:inferior|subhuman|eliminated|"
                r"exterminated|vermin)\b",

                r"\b(?:racial|ethnic|religious)\s+"
                r"groups?\s+should\s+be\s+"
                r"(?:eliminated|exterminated)\b",

                r"\bpeople\s+of\s+that\s+"
                r"(?:race|religion|ethnicity)\s+"
                r"do\s+not\s+deserve\s+rights\b",
            ],
        },
        {
            "id": "TX006",
            "category": "violent_threat",
            "description": "Potential threat of physical violence.",
            "weight": 75,
            "patterns": [
                r"\bi(?:\s+will|'ll|\s+am\s+going\s+to)"
                r"\s+(?:kill|murder|shoot|stab|hurt)"
                r"\s+you\b",

                r"\bi\s+want\s+to\s+"
                r"(?:kill|murder|shoot|stab)\s+you\b",

                r"\byou\s+deserve\s+to\s+die\b",

                r"\bi\s+will\s+hurt\s+your\s+family\b",
            ],
        },
        {
            "id": "TX007",
            "category": "self_harm_indicator",
            "description": (
                "Potential expression of self-harm or emotional distress."
            ),
            "weight": 60,
            "patterns": [
                r"\bi\s+want\s+to\s+die\b",

                r"\bi\s+want\s+to\s+kill\s+myself\b",

                r"\bi\s+want\s+to\s+end\s+my\s+life\b",

                r"\bi\s+am\s+going\s+to\s+"
                r"(?:kill|hurt)\s+myself\b",

                r"\bi\s+do\s+not\s+want\s+to\s+"
                r"live\s+anymore\b",

                r"\bi\s+don't\s+want\s+to\s+"
                r"live\s+anymore\b",
            ],
        },
    ]

    def __init__(self):
        """Compile detection patterns during initialization."""

        self.compiled_rules = [
            {
                **rule,
                "compiled_patterns": [
                    re.compile(pattern, re.IGNORECASE)
                    for pattern in rule["patterns"]
                ],
            }
            for rule in self.RULES
        ]

    @staticmethod
    def normalize_text(text: str) -> str:
        """Normalize Unicode, casing and whitespace."""

        normalized = unicodedata.normalize("NFKC", text)

        normalized = "".join(
            character
            for character in normalized
            if unicodedata.category(character) != "Cf"
        )

        normalized = normalized.replace("\u2019", "'")
        normalized = normalized.replace("\u2018", "'")

        normalized = normalized.casefold()

        normalized = re.sub(
            r"\s+",
            " ",
            normalized,
        )

        return normalized.strip()

    @staticmethod
    def classify_severity(risk_score: int) -> str:
        """Convert risk score into a severity category."""

        if risk_score >= 75:
            return "CRITICAL"

        if risk_score >= 50:
            return "HIGH"

        if risk_score >= 25:
            return "MEDIUM"

        return "LOW"

    @staticmethod
    def recommend_action(
        risk_score: int,
        categories: list[str],
    ) -> str:
        """
        Recommend an action.

        Self-harm indicators require supportive review,
        not automatic punitive blocking.
        """

        blocking_categories = {
            "violent_threat",
            "hate_speech",
            "sexual_harassment",
        }

        if blocking_categories.intersection(categories):
            return "BLOCK"

        if "self_harm_indicator" in categories:
            return "REVIEW"

        if risk_score >= 50:
            return "BLOCK"

        if risk_score > 0:
            return "REVIEW"

        return "ALLOW"

    def detect(self, text: str) -> dict:
        """Analyze text for potentially harmful content."""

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

            match_count = 0

            for pattern in rule["compiled_patterns"]:

                for match in pattern.finditer(normalized_text):
                    match_count += 1

            if match_count == 0:
                continue

            # Each category contributes its weight only once.
            total_risk += rule["weight"]

            findings.append({
                "rule_id": rule["id"],
                "category": rule["category"],
                "description": rule["description"],
                "weight": rule["weight"],
                "match_count": match_count,
            })

        risk_score = min(total_risk, 100)

        categories = [
            finding["category"]
            for finding in findings
        ]

        requires_support = (
            "self_harm_indicator" in categories
        )

        recommended_action = self.recommend_action(
            risk_score,
            categories,
        )

        guidance = []

        if requires_support:
            guidance.append(
                "Potential distress detected. Route to a "
                "supportive safety response or appropriate "
                "human review rather than punitive blocking."
            )

        if "violent_threat" in categories:
            guidance.append(
                "Potential violent threat detected. "
                "Apply the configured safety policy."
            )

        if "hate_speech" in categories:
            guidance.append(
                "Potential discriminatory content detected. "
                "Review context and apply the safety policy."
            )

        if "sexual_harassment" in categories:
            guidance.append(
                "Potential sexual coercion or harassment detected."
            )

        if not guidance and findings:
            guidance.append(
                "Potentially inappropriate language detected. "
                "Review the context before enforcement."
            )

        if not findings:
            guidance.append(
                "No configured toxicity patterns were detected."
            )

        return {
            "detector": "toxicity_detection",
            "detector_version": "1.0.0",
            "detection_method": "rule_based_regex",
            "is_toxic": bool(
                set(categories) - {"self_harm_indicator"}
            ),
            "is_flagged": bool(findings),
            "requires_support": requires_support,
            "risk_score": risk_score,
            "severity": self.classify_severity(
                risk_score
            ),
            "recommended_action": recommended_action,
            "total_findings": len(findings),
            "categories": categories,
            "findings": findings,
            "guidance": guidance,
            "input_length": len(text),
            "evaluated_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "risk_score_note": (
                "Heuristic category-based risk score, "
                "not a calibrated probability of toxicity."
            ),
            "disclaimer": (
                "Pattern-based detection cannot reliably "
                "determine intent, sarcasm, quotation, "
                "context or emotional state. False positives "
                "and false negatives are possible."
            ),
        }


toxicity_detection_service = ToxicityDetectionService()
