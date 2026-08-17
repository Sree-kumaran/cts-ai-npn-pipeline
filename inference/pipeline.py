"""
Phase 9 — Complete Non-ML Inference Pipeline.

Wires together every component built in Phases 2-8 into a single
end-to-end pipeline:

    Claim -> Extractor -> Rule Engine -> Decision Aggregator (mock ML)
          -> RAG -> Prompt Generator -> PriorAuthLM -> Decoder -> Validator
          -> Final Result

This is the milestone: the entire architecture works EXCEPT for real ML.
Priority/criticality still come from mock_ml_prediction() — real XGBoost
models are only mounted in Phase 10.
"""

from __future__ import annotations
from typing import Any

from inference.schemas import ClaimInput, FinalInferenceResult
from inference.extractor import extract_claim
from inference.rule_engine import run_rule_engine
from inference.decision_aggregator.aggregator import aggregate_decision, mock_ml_prediction
from inference.rag import retrieve_policy_context
from inference.prompt_generator import build_prompt
from inference.priorauth_lm import PriorAuthLM
from inference.decoder import decode_and_validate, ExplanationValidationError


class PipelineError(Exception):
    """Raised when the pipeline cannot produce a final result."""
    pass


# ---------------------------------------------------------------------------
# PriorAuthLM is expensive to load, so the pipeline accepts an already-
# loaded instance (or lazily creates + caches its own) rather than
# reloading the model on every single claim.
# ---------------------------------------------------------------------------

_lm_instance: PriorAuthLM | None = None


def _get_lm() -> PriorAuthLM:
    global _lm_instance
    if _lm_instance is None:
        _lm_instance = PriorAuthLM()
        _lm_instance.load()
    return _lm_instance


def run_pipeline(raw_claim: dict[str, Any], lm: PriorAuthLM | None = None) -> FinalInferenceResult:
    """
    Run a raw claim through the complete non-ML inference pipeline.

    Parameters
    ----------
    raw_claim : dict
        Raw claim payload as received from the Backend/Provider.
    lm : PriorAuthLM, optional
        An already-loaded PriorAuthLM instance. If not provided, a shared
        module-level instance is lazily loaded and reused across calls.

    Returns
    -------
    FinalInferenceResult

    Raises
    ------
    PipelineError
        If any stage of the pipeline fails.
    """
    # Step 1: Claim extraction -> canonical JSON
    claim: ClaimInput = extract_claim(raw_claim)

    # Step 2: Rule Engine
    rule_result = run_rule_engine(claim)

    # Step 3: Decision Aggregator (mock ML — real XGBoost arrives in Phase 10)
    ml_result = mock_ml_prediction()
    decision = aggregate_decision(rule_result, ml_result)

    # Step 4: RAG — retrieve relevant policy context
    policy_context = retrieve_policy_context(claim)

    # Step 5: Prompt Generator
    prompt = build_prompt(
        claim=claim,
        rule_result=rule_result,
        decision=decision,
        policy_context=policy_context,
        ml_result=ml_result,
    )

    # Step 6: PriorAuthLM inference
    model = lm or _get_lm()
    lm_response = model.generate(prompt)

    # Step 7: Decoder + JSON Validation
    try:
        explanation = decode_and_validate(lm_response.raw_text, decision)
    except ExplanationValidationError as exc:
        raise PipelineError(f"Explanation validation failed: {exc}") from exc

    # Step 8: Final Result
    return FinalInferenceResult(
        claim_id=claim.claim_id,
        decision=decision,
        explanation=explanation,
    )