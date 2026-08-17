"""
Phase 6 — Prompt Generation.

Combines Claim JSON + Rule Engine Result + Decision + RAG Context + ML
Result (mock until Phase 10) into a single structured prompt for
PriorAuthLM.

This component does NOT call the LLM — it only builds the prompt string.
PriorAuthLM inference happens in Phase 7.
"""

from __future__ import annotations
import json

from inference.schemas import ClaimInput, RuleEngineResult, DecisionResult, MLPrediction


_SYSTEM_INSTRUCTIONS = (
    "You are PriorAuthLM, a clinical prior-authorization explanation assistant. "
    "You are given a claim, the matched business rules, the already-determined "
    "decision, and relevant policy context. "
    "Your ONLY job is to explain the decision that was already made. "
    "Do NOT change the decision, priority, or criticality. "
    "Respond with a clear, concise explanation grounded in the policy context provided."
)


def build_prompt(
    claim: ClaimInput,
    rule_result: RuleEngineResult,
    decision: DecisionResult,
    policy_context: list[dict[str, str]],
    ml_result: MLPrediction | None = None,
) -> str:
    """
    Build the PriorAuthLM prompt from all upstream pipeline components.

    Parameters
    ----------
    claim : ClaimInput
    rule_result : RuleEngineResult
    decision : DecisionResult
    policy_context : list[dict]
        Output of retrieve_policy_context() from Phase 5.
    ml_result : MLPrediction, optional
        Priority/criticality result — mock placeholder until Phase 10.
        If not provided, a null placeholder is used.

    Returns
    -------
    str
        The complete prompt to send to PriorAuthLM.
    """
    if ml_result is None:
        ml_result = MLPrediction(priority=None, criticality=None)

    payload = {
        "claim": {
            "claim_id": claim.claim_id,
            "diagnosis": claim.diagnosis,
            "procedure": claim.procedure,
            "clinical_information": claim.clinical_information,
        },
        "rule_engine_result": {
            "rule_status": rule_result.rule_status,
            "matched_rules": rule_result.matched_rules,
            "reasons": rule_result.reasons,
        },
        "decision": {
            "decision": decision.decision,
            "priority": decision.priority,
            "criticality": decision.criticality,
            "decision_reasons": decision.decision_reasons,
        },
        "ml_result": {
            "priority": ml_result.priority,
            "criticality": ml_result.criticality,
        },
        "policy_context": policy_context,
    }

    prompt = (
        f"{_SYSTEM_INSTRUCTIONS}\n\n"
        f"### Input Data\n"
        f"{json.dumps(payload, indent=2)}\n\n"
        f"### Task\n"
        f"Explain the decision above in JSON format with keys "
        f"\"summary\" (string) and \"reasons\" (list of strings), "
        f"grounded only in the policy context and decision reasons provided."
    )

    return prompt