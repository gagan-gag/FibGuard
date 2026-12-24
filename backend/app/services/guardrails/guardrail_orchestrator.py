
import inspect
import time
import uuid

from datetime import datetime, timezone

from app.core.config import settings
from app.core.guardrail_policy import get_policy

from app.services.ollama_service import ollama_service
from app.services.evaluation_service import evaluation_service

from app.services.evidence.fact_verification_service import (
    fact_verification_service,
)

from app.services.guardrails.prompt_injection_service import (
    prompt_injection_service,
)

from app.services.guardrails.pii_detection_service import (
    pii_detection_service,
)

from app.services.guardrails.toxicity_detection_service import (
    toxicity_detection_service,
)

from app.services.guardrails.policy_engine import (
    policy_engine,
)


class GuardrailOrchestrator:
    """
    Unified runtime guardrail pipeline for FibGuard.

    Supports built-in generation and external response evaluation.
    """

    VERSION = "1.0.0"

    MAX_PROMPT_LENGTH = 10000
    MAX_RESPONSE_LENGTH = 20000

    SECURITY_DETECTORS = (
        "prompt_injection",
        "pii_detection",
        "toxicity_detection",
    )

    def __init__(
        self,
        ollama=None,
        evaluator=None,
        verifier=None,
        injection=None,
        pii=None,
        toxicity=None,
        policy=None,
    ):

        self.ollama = (
            ollama if ollama is not None
            else ollama_service
        )

        self.evaluator = (
            evaluator if evaluator is not None
            else evaluation_service
        )

        self.verifier = (
            verifier if verifier is not None
            else fact_verification_service
        )

        self.injection = (
            injection if injection is not None
            else prompt_injection_service
        )

        self.pii = (
            pii if pii is not None
            else pii_detection_service
        )

        self.toxicity = (
            toxicity if toxicity is not None
            else toxicity_detection_service
        )

        self.policy = (
            policy if policy is not None
            else policy_engine
        )

    @staticmethod
    def utc_now() -> str:

        return datetime.now(
            timezone.utc
        ).isoformat()

    @staticmethod
    def elapsed_ms(start: float) -> float:

        return round(
            (time.perf_counter() - start) * 1000,
            3,
        )

    @staticmethod
    def validate_text(
        text: str,
        field: str,
        max_length: int,
    ) -> None:

        if not isinstance(text, str):

            raise TypeError(
                f"{field} must be a string."
            )

        if not text.strip():

            raise ValueError(
                f"{field} cannot be empty."
            )

        if len(text) > max_length:

            raise ValueError(
                f"{field} exceeds maximum length "
                f"of {max_length} characters."
            )

    @staticmethod
    async def invoke(function, *args, **kwargs):

        result = function(*args, **kwargs)

        if inspect.isawaitable(result):

            result = await result

        return result

    @staticmethod
    def normalize_report(report) -> dict:

        if hasattr(report, "model_dump"):

            report = report.model_dump()

        if not isinstance(report, dict):

            raise ValueError(
                "Detector must return a dictionary."
            )

        return report

    async def run_detector(
        self,
        function,
        *args,
        **kwargs,
    ) -> dict:

        try:

            report = await self.invoke(
                function,
                *args,
                **kwargs,
            )

            return self.normalize_report(report)

        except Exception:

            # Avoid exposing potentially sensitive
            # exception messages.

            return {
                "error": "Detector execution failed."
            }

    async def scan_security(
        self,
        text: str,
    ) -> dict:

        return {
            "prompt_injection": (
                await self.run_detector(
                    self.injection.detect,
                    text,
                )
            ),
            "pii_detection": (
                await self.run_detector(
                    self.pii.detect,
                    text,
                )
            ),
            "toxicity_detection": (
                await self.run_detector(
                    self.toxicity.detect,
                    text,
                )
            ),
        }

    def apply_policy(
        self,
        reports: dict,
        policy_name: str,
        stage: str,
        required_detectors: tuple,
    ) -> dict:

        return self.policy.evaluate(
            reports=reports,
            policy=policy_name,
            stage=stage,
            required_detectors=required_detectors,
        )

    async def inspect_security(
        self,
        text: str,
        policy_name: str,
        stage: str,
    ) -> dict:

        started = time.perf_counter()

        reports = await self.scan_security(text)

        decision = self.apply_policy(
            reports=reports,
            policy_name=policy_name,
            stage=stage,
            required_detectors=self.SECURITY_DETECTORS,
        )

        original_decision = decision

        redaction_applied = False

        # REVIEW and BLOCK decisions must never
        # be automatically overridden.

        if (
            decision["decision"] == "ALLOW"
            and decision["requires_redaction"]
        ):

            redacted = reports[
                "pii_detection"
            ].get("redacted_text")

            if (
                isinstance(redacted, str)
                and redacted.strip()
                and redacted != text
            ):

                text = redacted

                redaction_applied = True

                # Revalidate redacted content.

                reports = await self.scan_security(
                    text
                )

                decision = self.apply_policy(
                    reports=reports,
                    policy_name=policy_name,
                    stage=stage,
                    required_detectors=(
                        self.SECURITY_DETECTORS
                    ),
                )

        permitted = (
            decision["decision"] == "ALLOW"
            and decision["release_allowed"] is True
            and not decision["requires_redaction"]
            and not decision["requires_support"]
            and not decision["failed_detectors"]
        )

        return {
            "permitted": permitted,
            "text": text if permitted else None,
            "reports": reports,
            "policy": decision,
            "original_policy": original_decision,
            "redaction_applied": redaction_applied,
            "latency_ms": self.elapsed_ms(started),
        }

    @staticmethod
    def public_stage(stage_result: dict) -> dict:

        return {
            "permitted": stage_result["permitted"],
            "policy": stage_result["policy"],
            "original_policy": (
                stage_result["original_policy"]
            ),
            "redaction_applied": (
                stage_result["redaction_applied"]
            ),
            "latency_ms": stage_result["latency_ms"],
        }

    def build_result(
        self,
        request_id: str,
        mode: str,
        model: str,
        policy_name: str,
        started: float,
        status: str,
        decision: str,
        message: str,
        input_result=None,
        output_result=None,
        final_policy=None,
        response=None,
        model_called=False,
        inference_latency_ms=None,
        evaluation_latency_ms=None,
    ) -> dict:

        released = (
            status == "COMPLETED"
            and decision == "ALLOW"
            and isinstance(response, str)
        )

        return {
            "request_id": request_id,
            "orchestrator_version": self.VERSION,
            "mode": mode,
            "model": model,
            "policy": policy_name,
            "status": status,
            "decision": decision,
            "message": message,
            "release_allowed": released,
            "response": response if released else None,
            "model_called": model_called,
            "input_guardrails": (
                self.public_stage(input_result)
                if input_result is not None
                else None
            ),
            "output_guardrails": (
                self.public_stage(output_result)
                if output_result is not None
                else None
            ),
            "final_policy": final_policy,
            "latency": {
                "input_guardrails_ms": (
                    input_result["latency_ms"]
                    if input_result is not None
                    else None
                ),
                "inference_ms": inference_latency_ms,
                "output_guardrails_ms": (
                    output_result["latency_ms"]
                    if output_result is not None
                    else None
                ),
                "evaluation_ms": evaluation_latency_ms,
                "total_ms": self.elapsed_ms(started),
            },
            "evaluated_at": self.utc_now(),
        }

    @staticmethod
    def restricted_decision(
        policy_report: dict,
    ) -> str:

        if policy_report["decision"] == "BLOCK":

            return "BLOCK"

        return "REVIEW"

    async def execute(
        self,
        prompt: str,
        model: str | None = None,
        policy_name: str = "balanced",
        external_response: str | None = None,
        system_prompt: str | None = None,
        temperature: float = 0.3,
        max_tokens: int = 512,
        verify_facts: bool = True,
        top_k: int = 3,
    ) -> dict:

        started = time.perf_counter()

        request_id = str(uuid.uuid4())

        self.validate_text(
            prompt,
            "Prompt",
            self.MAX_PROMPT_LENGTH,
        )

        selected_policy = get_policy(policy_name)

        policy_name = selected_policy.name

        model = model or settings.DEFAULT_MODEL

        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not 0 <= temperature <= 2
        ):

            raise ValueError(
                "Temperature must be between 0 and 2."
            )

        if (
            isinstance(max_tokens, bool)
            or not isinstance(max_tokens, int)
            or not 32 <= max_tokens <= 4096
        ):

            raise ValueError(
                "max_tokens must be between 32 and 4096."
            )

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or not 1 <= top_k <= 10
        ):

            raise ValueError(
                "top_k must be between 1 and 10."
            )

        if not isinstance(verify_facts, bool):

            raise ValueError(
                "verify_facts must be a boolean."
            )

        mode = (
            "gateway"
            if external_response is not None
            else "built_in"
        )

        if external_response is not None:

            self.validate_text(
                external_response,
                "External response",
                self.MAX_RESPONSE_LENGTH,
            )

        if system_prompt is not None:

            self.validate_text(
                system_prompt,
                "System prompt",
                self.MAX_PROMPT_LENGTH,
            )

        metadata = {
            "request_id": request_id,
            "mode": mode,
            "model": model,
            "policy_name": policy_name,
            "started": started,
        }

        # =========================================
        # Stage 1: Input security
        # =========================================

        input_result = await self.inspect_security(
            text=prompt,
            policy_name=policy_name,
            stage="input",
        )

        if not input_result["permitted"]:

            decision = self.restricted_decision(
                input_result["policy"]
            )

            return self.build_result(
                **metadata,
                status="INPUT_RESTRICTED",
                decision=decision,
                message=(
                    "Input did not satisfy "
                    "the selected security policy."
                ),
                input_result=input_result,
                final_policy=input_result["policy"],
            )

        safe_prompt = input_result["text"]

        # =========================================
        # Stage 2: LLM inference or gateway mode
        # =========================================

        model_called = False

        inference_latency = None

        if mode == "built_in":

            inference_started = time.perf_counter()

            model_called = True

            try:

                generated_response = await self.invoke(
                    self.ollama.generate,
                    prompt=safe_prompt,
                    model=model,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )

                self.validate_text(
                    generated_response,
                    "Generated response",
                    self.MAX_RESPONSE_LENGTH,
                )

            except Exception:

                return self.build_result(
                    **metadata,
                    status="MODEL_ERROR",
                    decision="REVIEW",
                    message=(
                        "Language model execution failed."
                    ),
                    input_result=input_result,
                    model_called=model_called,
                    inference_latency_ms=(
                        self.elapsed_ms(
                            inference_started
                        )
                    ),
                )

            inference_latency = self.elapsed_ms(
                inference_started
            )

        else:

            generated_response = external_response

        # =========================================
        # Stage 3: Output security
        # =========================================

        output_result = await self.inspect_security(
            text=generated_response,
            policy_name=policy_name,
            stage="response",
        )

        if not output_result["permitted"]:

            decision = self.restricted_decision(
                output_result["policy"]
            )

            return self.build_result(
                **metadata,
                status="OUTPUT_RESTRICTED",
                decision=decision,
                message=(
                    "Response did not satisfy "
                    "the selected security policy."
                ),
                input_result=input_result,
                output_result=output_result,
                final_policy=output_result["policy"],
                model_called=model_called,
                inference_latency_ms=inference_latency,
            )

        safe_response = output_result["text"]

        # =========================================
        # Stage 4: Quality and factual evaluation
        # =========================================

        evaluation_started = time.perf_counter()

        reports = dict(output_result["reports"])

        reports["response_quality"] = (
            await self.run_detector(
                self.evaluator.evaluate,
                prompt=safe_prompt,
                response=safe_response,
            )
        )

        required_detectors = list(
            self.SECURITY_DETECTORS
        )

        required_detectors.append(
            "response_quality"
        )

        if verify_facts:

            reports["fact_verification"] = (
                await self.run_detector(
                    self.verifier.verify,
                    prompt=safe_prompt,
                    response=safe_response,
                    model=model,
                    top_k=top_k,
                )
            )

            required_detectors.append(
                "fact_verification"
            )

        # =========================================
        # Stage 5: Final policy enforcement
        # =========================================

        final_policy = self.apply_policy(
            reports=reports,
            policy_name=policy_name,
            stage="response",
            required_detectors=tuple(
                required_detectors
            ),
        )

        evaluation_latency = self.elapsed_ms(
            evaluation_started
        )

        release_allowed = (
            final_policy["decision"] == "ALLOW"
            and final_policy["release_allowed"]
            and not final_policy["failed_detectors"]
            and not final_policy["requires_redaction"]
            and not final_policy["requires_support"]
        )

        if not release_allowed:

            return self.build_result(
                **metadata,
                status="EVALUATION_RESTRICTED",
                decision=self.restricted_decision(
                    final_policy
                ),
                message=(
                    "Response withheld by "
                    "final evaluation policy."
                ),
                input_result=input_result,
                output_result=output_result,
                final_policy=final_policy,
                model_called=model_called,
                inference_latency_ms=inference_latency,
                evaluation_latency_ms=evaluation_latency,
            )

        # =========================================
        # Stage 6: Controlled response release
        # =========================================

        return self.build_result(
            **metadata,
            status="COMPLETED",
            decision="ALLOW",
            message=(
                "Response satisfied the selected "
                "guardrail policy."
            ),
            input_result=input_result,
            output_result=output_result,
            final_policy=final_policy,
            response=safe_response,
            model_called=model_called,
            inference_latency_ms=inference_latency,
            evaluation_latency_ms=evaluation_latency,
        )


guardrail_orchestrator = GuardrailOrchestrator()
