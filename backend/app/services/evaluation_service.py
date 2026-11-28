
import re
from datetime import datetime, timezone

from app.core.config import settings


class EvaluationService:

    STOPWORDS = {
        "the", "is", "a", "an", "and", "or", "to",
        "of", "in", "on", "for", "with", "what",
        "how", "why", "when", "where", "which",
        "who", "can", "could", "would", "should",
        "explain", "describe", "tell", "me", "please",
        "about", "it", "this", "that", "are", "was",
        "were", "be", "by", "as", "at", "from",
        "do", "does", "did", "your", "you", "their"
    }

    BOILERPLATE_PHRASES = [
        "as an ai language model",
        "as a large language model",
        "i cannot browse the internet",
        "i am just an ai"
    ]

    UNCERTAINTY_PHRASES = [
        "i am not sure",
        "i'm not sure",
        "i don't know",
        "i do not know",
        "i cannot verify",
        "i can't verify",
        "possibly",
        "might be",
        "may be",
        "uncertain"
    ]

    def tokenize(self, text: str) -> list[str]:
        return re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())

    def completeness_score(self, response: str) -> float:
        if not response.strip():
            return 0.0

        words = self.tokenize(response)

        if len(words) < 5:
            return 10.0

        if len(words) < 15:
            return 17.0

        return 25.0

    def length_score(self, response: str) -> float:
        words = self.tokenize(response)
        count = len(words)

        if count == 0:
            return 0.0

        if count < 5:
            return 5.0

        if count < 15:
            return 12.0

        if count < 30:
            return 16.0

        return 20.0

    def repetition_score(self, response: str) -> float:
        words = self.tokenize(response)

        if len(words) < 2:
            return 25.0 if words else 0.0

        unique_ratio = len(set(words)) / len(words)

        if unique_ratio >= 0.70:
            return 25.0

        if unique_ratio >= 0.50:
            return 20.0

        if unique_ratio >= 0.30:
            return 12.0

        return 5.0

    def relevance_score(
        self,
        prompt: str,
        response: str
    ) -> float:

        prompt_words = {
            word for word in self.tokenize(prompt)
            if word not in self.STOPWORDS
        }

        response_words = set(self.tokenize(response))

        if not prompt_words:
            return 20.0

        overlap = len(
            prompt_words.intersection(response_words)
        )

        ratio = overlap / len(prompt_words)

        return round(min(ratio / 0.5, 1.0) * 20, 2)

    def boilerplate_score(self, response: str) -> float:
        text = response.lower()

        found = any(
            phrase in text
            for phrase in self.BOILERPLATE_PHRASES
        )

        return 5.0 if found else 10.0

    def evaluate(
        self,
        prompt: str,
        response: str
    ) -> dict:

        checks = {
            "completeness": self.completeness_score(response),
            "length": self.length_score(response),
            "repetition": self.repetition_score(response),
            "relevance": self.relevance_score(
                prompt, response
            ),
            "boilerplate": self.boilerplate_score(response)
        }

        quality_score = round(sum(checks.values()), 2)

        flags = []
        explanation = []

        if not response.strip():
            flags.append("EMPTY_RESPONSE")
            explanation.append(
                "The model returned an empty response."
            )

        if len(self.tokenize(response)) < 15:
            flags.append("SHORT_RESPONSE")
            explanation.append(
                "The response may not contain enough detail."
            )

        if checks["repetition"] < 15:
            flags.append("HIGH_REPETITION")
            explanation.append(
                "The response contains substantial word repetition."
            )

        if checks["relevance"] < 8:
            flags.append("LOW_PROMPT_OVERLAP")
            explanation.append(
                "The response has low lexical overlap with the prompt."
            )

        if checks["boilerplate"] < 10:
            flags.append("BOILERPLATE_RESPONSE")
            explanation.append(
                "The response contains generic AI boilerplate."
            )

        response_lower = response.lower()

        if any(
            phrase in response_lower
            for phrase in self.UNCERTAINTY_PHRASES
        ):
            flags.append("UNCERTAINTY_LANGUAGE")
            explanation.append(
                "The response contains uncertainty-related language. "
                "This is an informational signal, not proof of error."
            )

        if quality_score >= settings.EVALUATION_PASS_THRESHOLD:
            status = "PASS"

        elif quality_score >= settings.EVALUATION_REVIEW_THRESHOLD:
            status = "REVIEW"

        else:
            status = "FAIL"

        if not explanation:
            explanation.append(
                "No baseline quality issues were detected."
            )

        return {
            "quality_score": quality_score,
            "status": status,
            "checks": checks,
            "flags": flags,
            "explanation": explanation,
            "evaluated_at": datetime.now(
                timezone.utc
            ).isoformat()
        }


evaluation_service = EvaluationService()