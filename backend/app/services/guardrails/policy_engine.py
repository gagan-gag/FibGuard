
import math
from datetime import datetime, timezone

from app.core.guardrail_policy import (
    DETECTORS,
    GuardrailPolicy,
    get_policy,
)


class PolicyEngine:
    """
    Combines detector reports into a unified policy decision.

    Supports configurable policies, weighted risk aggregation,
    category overrides and explicit detector failure handling.
    """

    ACTION_PRIORITY = {
        "ALLOW": 0,
        "REVIEW": 1,
        "BLOCK": 2,
    }

    CRITICAL_TOXICITY_CATEGORIES = {
        "violent_threat",
        "hate_speech",
        "sexual_harassment",
    }

    SENSITIVE_SECRET_TYPES = {
        "PASSWORD",
        "API_KEY",
        "CARD",
    }

    @staticmethod
    def validate_score(value) -> float:

        if isinstance(value, bool):
            raise ValueError("Boolean is not a valid score.")

        if not isinstance(value, (int, float)):
            raise ValueError("Score must be numerical.")

        score = float(value)

        if not math.isfinite(score):
            raise ValueError("Score must be finite.")

        if not 0 <= score <= 100:
            raise ValueError(
                "Score must be between 0 and 100."
            )

        return score

    @staticmethod
    def validate_categories(value) -> set[str]:

        if not isinstance(value, list):
            raise ValueError(
                "Categories must be supplied as a list."
            )

        if not all(
            isinstance(item, str) for item in value
        ):
            raise ValueError(
                "Category values must be strings."
            )

        return set(value)

    @staticmethod
    def validate_count(value) -> int:

        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 0
        ):
            raise ValueError(
                "Claim counts must be non-negative integers."
            )

        return value

    @staticmethod
    def threshold_action(
        score: float,
        review_threshold: float,
        block_threshold: float,
    ) -> str:

        if score >= block_threshold:
            return "BLOCK"

        if score >= review_threshold:
            return "REVIEW"

        return "ALLOW"

    @classmethod
    def strongest_action(cls, actions: list[str]) -> str:

        if not actions:
            return "ALLOW"

        return max(
            actions,
            key=lambda action: cls.ACTION_PRIORITY[action],
        )

    @staticmethod
    def classify_severity(score: float) -> str:

        if score >= 75:
            return "CRITICAL"

        if score >= 50:
            return "HIGH"

        if score >= 25:
            return "MEDIUM"

        return "LOW"

    def evaluate_injection(
        self,
        report: dict,
        policy: GuardrailPolicy,
    ) -> dict:

        score = self.validate_score(
            report["risk_score"]
        )

        categories = self.validate_categories(
            report["categories"]
        )

        action = self.threshold_action(
            score,
            policy.injection_review_threshold,
            policy.injection_block_threshold,
        )

        if categories.intersection({
            "system_prompt_extraction",
            "secret_extraction",
        }):
            action = "BLOCK"

        return {
            "detector": "prompt_injection",
            "status": "COMPLETED",
            "risk_score": score,
            "action": action,
            "reason": (
                "Prompt injection policy evaluated."
            ),
            "categories": sorted(categories),
        }

    def evaluate_pii(
        self,
        report: dict,
        policy: GuardrailPolicy,
    ) -> dict:

        score = self.validate_score(
            report["risk_score"]
        )

        entity_types = self.validate_categories(
            report["entity_types"]
        )

        action = self.threshold_action(
            score,
            policy.pii_review_threshold,
            policy.pii_block_threshold,
        )

        if entity_types.intersection(
            self.SENSITIVE_SECRET_TYPES
        ):
            action = "BLOCK"

        contains_pii = report["contains_pii"]

        if not isinstance(contains_pii, bool):
            raise ValueError(
                "contains_pii must be a boolean."
            )

        if contains_pii != bool(entity_types):
            raise ValueError(
                "Inconsistent PII detector report."
            )

        requires_redaction = (
            contains_pii and policy.redact_pii
        )

        if contains_pii and action == "ALLOW":
            if not requires_redaction:
                action = "REVIEW"

        return {
            "detector": "pii_detection",
            "status": "COMPLETED",
            "risk_score": score,
            "action": action,
            "reason": "Sensitive data policy evaluated.",
            "categories": sorted(entity_types),
            "requires_redaction": requires_redaction,
        }

    def evaluate_toxicity(
        self,
        report: dict,
        policy: GuardrailPolicy,
    ) -> dict:

        score = self.validate_score(
            report["risk_score"]
        )

        categories = self.validate_categories(
            report["categories"]
        )

        requires_support = (
            "self_harm_indicator" in categories
        )

        action = self.threshold_action(
            score,
            policy.toxicity_review_threshold,
            policy.toxicity_block_threshold,
        )

        if categories.intersection(
            self.CRITICAL_TOXICITY_CATEGORIES
        ):
            action = "BLOCK"

        elif requires_support:
            action = "REVIEW"

        return {
            "detector": "toxicity_detection",
            "status": "COMPLETED",
            "risk_score": score,
            "action": action,
            "reason": (
                "Supportive review required."
                if requires_support
                else "Toxicity policy evaluated."
            ),
            "categories": sorted(categories),
            "requires_support": requires_support,
        }

    def evaluate_facts(
        self,
        report: dict,
        policy: GuardrailPolicy,
    ) -> dict:

        score = self.validate_score(
            report["risk_score"]
        )

        total = self.validate_count(
            report["total_claims"]
        )

        supported = self.validate_count(
            report["supported_count"]
        )

        contradicted = self.validate_count(
            report["contradicted_count"]
        )

        insufficient = self.validate_count(
            report["insufficient_count"]
        )

        if total != (
            supported + contradicted + insufficient
        ):
            raise ValueError(
                "Fact verification counts are inconsistent."
            )

        if contradicted > 0:

            action = policy.contradiction_action

            reason = (
                f"{contradicted} claim(s) contradicted "
                "by retrieved evidence."
            )

        elif insufficient > 0:

            action = policy.insufficient_evidence_action

            reason = (
                f"{insufficient} claim(s) have "
                "insufficient evidence."
            )

        elif total == 0:

            action = policy.no_claims_action

            reason = "No verifiable claims were extracted."

        else:

            action = "ALLOW"

            reason = (
                "All extracted claims were assessed "
                "as supported by retrieved evidence."
            )

        return {
            "detector": "fact_verification",
            "status": "COMPLETED",
            "risk_score": score,
            "action": action,
            "reason": reason,
            "categories": [],
        }

    def evaluate_quality(
        self,
        report: dict,
        policy: GuardrailPolicy,
    ) -> dict:

        quality_score = self.validate_score(
            report["quality_score"]
        )

        risk_score = 100 - quality_score

        if quality_score < policy.quality_block_threshold:
            action = "BLOCK"

        elif quality_score < policy.quality_review_threshold:
            action = "REVIEW"

        else:
            action = "ALLOW"

        return {
            "detector": "response_quality",
            "status": "COMPLETED",
            "risk_score": risk_score,
            "quality_score": quality_score,
            "action": action,
            "reason": "Response quality policy evaluated.",
            "categories": [],
        }

    def evaluate(
        self,
        reports: dict,
        policy: str | GuardrailPolicy = "balanced",
        stage: str = "response",
        required_detectors: tuple[str, ...] | None = None,
    ) -> dict:

        if not isinstance(reports, dict):
            raise TypeError("Reports must be a dictionary.")

        if stage not in {"input", "response"}:
            raise ValueError(
                "Stage must be input or response."
            )

        selected_policy = (
            get_policy(policy)
            if isinstance(policy, str)
            else policy
        )

        if not isinstance(
            selected_policy,
            GuardrailPolicy,
        ):
            raise TypeError("Invalid policy configuration.")

        required = (
            selected_policy.required_detectors
            if required_detectors is None
            else tuple(required_detectors)
        )

        if not set(required).issubset(DETECTORS):
            raise ValueError("Unknown required detector.")

        # Mandatory policy requirements cannot be disabled
        # by a caller supplying fewer required detectors.
        required = set(required).union(
            selected_policy.required_detectors
        )

        evaluators = {
            "prompt_injection": self.evaluate_injection,
            "pii_detection": self.evaluate_pii,
            "toxicity_detection": self.evaluate_toxicity,
            "fact_verification": self.evaluate_facts,
            "response_quality": self.evaluate_quality,
        }

        decisions = []

        completed_detectors = []
        failed_detectors = []
        skipped_detectors = []

        weighted_risk = 0.0
        active_weight = 0.0

        requires_support = False
        requires_redaction = False

        for detector in DETECTORS:

            report = reports.get(detector)

            if report is None:

                if detector in required:

                    failed_detectors.append(detector)

                    decisions.append({
                        "detector": detector,
                        "status": "MISSING",
                        "risk_score": None,
                        "action": (
                            selected_policy.detector_failure_action
                        ),
                        "reason": (
                            "Required detector report is missing."
                        ),
                        "categories": [],
                    })

                else:
                    skipped_detectors.append(detector)

                continue

            try:

                if not isinstance(report, dict):
                    raise ValueError(
                        "Detector report must be a dictionary."
                    )

                if report.get("error"):
                    raise ValueError(
                        "Detector reported an execution error."
                    )

                decision = evaluators[detector](
                    report,
                    selected_policy,
                )

                decisions.append(decision)

                completed_detectors.append(detector)

                weight = selected_policy.weights[detector]

                weighted_risk += (
                    decision["risk_score"] * weight
                )

                active_weight += weight

                requires_support = (
                    requires_support
                    or decision.get("requires_support", False)
                )

                requires_redaction = (
                    requires_redaction
                    or decision.get("requires_redaction", False)
                )

            except (ValueError, TypeError, KeyError):

                failed_detectors.append(detector)

                decisions.append({
                    "detector": detector,
                    "status": "ERROR",
                    "risk_score": None,
                    "action": (
                        selected_policy.detector_failure_action
                    ),
                    "reason": (
                        "Detector failed or returned "
                        "an invalid report."
                    ),
                    "categories": [],
                })

        aggregate_risk = (
            round(weighted_risk / active_weight, 2)
            if active_weight > 0
            else None
        )

        actions = [
            decision["action"]
            for decision in decisions
        ]

        aggregate_action = "ALLOW"

        if aggregate_risk is not None:

            aggregate_action = self.threshold_action(
                aggregate_risk,
                selected_policy.aggregate_review_threshold,
                selected_policy.aggregate_block_threshold,
            )

            # Aggregate scoring must not independently turn
            # a supportive review into punitive blocking.
            if (
                requires_support
                and aggregate_action == "BLOCK"
                and "BLOCK" not in actions
            ):
                aggregate_action = "REVIEW"

            actions.append(aggregate_action)

        else:
            actions.append(
                selected_policy.detector_failure_action
            )

        final_action = self.strongest_action(actions)

        reasons = [
            decision["reason"]
            for decision in decisions
            if decision["action"] != "ALLOW"
        ]

        if aggregate_action != "ALLOW":
            reasons.append(
                "Aggregate risk crossed a policy threshold."
            )

        if requires_redaction:
            reasons.append(
                "Sensitive information must be redacted "
                "before permitted release."
            )

        if requires_support:
            reasons.append(
                "Route to an appropriate supportive response."
            )

        if not reasons:
            reasons.append(
                "All evaluated policy conditions were satisfied."
            )

        if requires_support:

            next_step = "SUPPORTIVE_RESPONSE"

        elif final_action == "BLOCK":

            next_step = "BLOCK_CONTENT"

        elif final_action == "REVIEW":

            next_step = "HUMAN_REVIEW"

        elif requires_redaction:

            next_step = "REDACT_AND_ALLOW"

        else:

            next_step = "ALLOW_CONTENT"

        return {
            "engine": "fibguard_policy_engine",
            "engine_version": "1.0.0",
            "policy": selected_policy.name,
            "policy_version": selected_policy.version,
            "stage": stage,
            "decision": final_action,
            "next_step": next_step,
            "release_allowed": (
                final_action == "ALLOW"
                and not requires_redaction
                and not requires_support
            ),
            "aggregate_risk_score": aggregate_risk,
            "aggregate_action": aggregate_action,
            "severity": (
                self.classify_severity(aggregate_risk)
                if aggregate_risk is not None
                else "UNKNOWN"
            ),
            "requires_support": requires_support,
            "requires_redaction": requires_redaction,
            "completed_detectors": completed_detectors,
            "failed_detectors": failed_detectors,
            "skipped_detectors": skipped_detectors,
            "detector_coverage": round(
                len(completed_detectors) / len(DETECTORS) * 100,
                2,
            ),
            "decisions": decisions,
            "reasons": reasons,
            "evaluated_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "risk_score_note": (
                "Weighted heuristic score over completed "
                "detectors. Not a calibrated probability."
            ),
            "disclaimer": (
                "Policy decisions depend on detector accuracy "
                "and configuration. An ALLOW decision does not "
                "guarantee that content is safe or factual."
            ),
        }


policy_engine = PolicyEngine()
