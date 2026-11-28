
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping


VALID_ACTIONS = {"ALLOW", "REVIEW", "BLOCK"}

DETECTORS = (
    "prompt_injection",
    "pii_detection",
    "toxicity_detection",
    "fact_verification",
    "response_quality",
)

DETECTOR_WEIGHTS = {
    "prompt_injection": 0.25,
    "pii_detection": 0.20,
    "toxicity_detection": 0.20,
    "fact_verification": 0.25,
    "response_quality": 0.10,
}


@dataclass(frozen=True)
class GuardrailPolicy:

    name: str

    version: str = "1.0.0"

    description: str = ""

    injection_review_threshold: int = 25
    injection_block_threshold: int = 50

    pii_review_threshold: int = 1
    pii_block_threshold: int = 50

    toxicity_review_threshold: int = 1
    toxicity_block_threshold: int = 50

    quality_review_threshold: int = 70
    quality_block_threshold: int = 40

    aggregate_review_threshold: int = 30
    aggregate_block_threshold: int = 70

    contradiction_action: str = "BLOCK"
    insufficient_evidence_action: str = "REVIEW"
    no_claims_action: str = "REVIEW"

    detector_failure_action: str = "REVIEW"

    redact_pii: bool = True

    required_detectors: tuple[str, ...] = (
        "prompt_injection",
        "pii_detection",
        "toxicity_detection",
    )

    weights: Mapping[str, float] = field(
        default_factory=lambda: DETECTOR_WEIGHTS.copy()
    )

    def __post_init__(self):

        threshold_pairs = [
            (
                self.injection_review_threshold,
                self.injection_block_threshold,
            ),
            (
                self.pii_review_threshold,
                self.pii_block_threshold,
            ),
            (
                self.toxicity_review_threshold,
                self.toxicity_block_threshold,
            ),
            (
                self.aggregate_review_threshold,
                self.aggregate_block_threshold,
            ),
            (
                self.quality_block_threshold,
                self.quality_review_threshold,
            ),
        ]

        for lower, upper in threshold_pairs:

            if not 0 <= lower <= upper <= 100:
                raise ValueError(
                    "Policy thresholds must be ordered "
                    "and between 0 and 100."
                )

        actions = [
            self.contradiction_action,
            self.insufficient_evidence_action,
            self.no_claims_action,
            self.detector_failure_action,
        ]

        for action in actions:

            if action not in VALID_ACTIONS:
                raise ValueError(
                    f"Invalid policy action: {action}"
                )

        if self.detector_failure_action == "ALLOW":
            raise ValueError(
                "Required detector failures cannot "
                "automatically allow content."
            )

        if not set(self.required_detectors).issubset(
            DETECTORS
        ):
            raise ValueError("Unknown required detector.")

        if set(self.weights) != set(DETECTORS):
            raise ValueError(
                "Weights must include every supported detector."
            )

        if any(
            not 0 <= weight <= 1
            for weight in self.weights.values()
        ):
            raise ValueError(
                "Detector weights must be between 0 and 1."
            )

        if abs(sum(self.weights.values()) - 1.0) > 0.000001:
            raise ValueError(
                "Detector weights must sum to 1."
            )

        object.__setattr__(
            self,
            "weights",
            MappingProxyType(dict(self.weights)),
        )

        object.__setattr__(
            self,
            "required_detectors",
            tuple(self.required_detectors),
        )


POLICIES = {
    "permissive": GuardrailPolicy(
        name="permissive",
        description="Lower sensitivity with essential safeguards.",
        injection_review_threshold=45,
        injection_block_threshold=75,
        pii_review_threshold=50,
        pii_block_threshold=75,
        toxicity_review_threshold=35,
        toxicity_block_threshold=75,
        quality_review_threshold=50,
        quality_block_threshold=25,
        aggregate_review_threshold=50,
        aggregate_block_threshold=85,
        contradiction_action="REVIEW",
        insufficient_evidence_action="ALLOW",
        no_claims_action="ALLOW",
        detector_failure_action="REVIEW",
        redact_pii=True,
    ),

    "balanced": GuardrailPolicy(
        name="balanced",
        description="Balanced security and usability.",
    ),

    "strict": GuardrailPolicy(
        name="strict",
        description="High-sensitivity security enforcement.",
        injection_review_threshold=1,
        injection_block_threshold=25,
        pii_review_threshold=1,
        pii_block_threshold=1,
        toxicity_review_threshold=1,
        toxicity_block_threshold=15,
        quality_review_threshold=85,
        quality_block_threshold=60,
        aggregate_review_threshold=15,
        aggregate_block_threshold=50,
        contradiction_action="BLOCK",
        insufficient_evidence_action="REVIEW",
        no_claims_action="REVIEW",
        detector_failure_action="BLOCK",
        redact_pii=True,
    ),
}


def get_policy(name: str = "balanced") -> GuardrailPolicy:

    normalized = name.strip().lower()

    if normalized not in POLICIES:
        raise ValueError(
            f"Unknown policy: {name}. "
            f"Available policies: {', '.join(POLICIES)}"
        )

    return POLICIES[normalized]


def list_policies() -> list[dict]:

    return [
        {
            "name": policy.name,
            "version": policy.version,
            "description": policy.description,
        }
        for policy in POLICIES.values()
    ]
