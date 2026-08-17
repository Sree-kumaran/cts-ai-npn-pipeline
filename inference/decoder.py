"""
Phase 8/9 (patched) — Decoder + JSON Validation.

Takes PriorAuthLM's raw text output and converts it into a validated
ExplanationResult. This is the safety boundary between free-form LLM
text and the structured data the rest of the system relies on.

Patch notes (post Phase 9 testing):
  - Use json.JSONDecoder.raw_decode() instead of json.loads() so a valid
    JSON object followed by trailing text/extra data is still accepted
    (LLMs commonly emit extra prose or a second object after the first).
  - "reasons" is no longer a hard-required field — it defaults to []
    if absent, matching the schema's own default.
  - If NO JSON object is present at all, fall back to treating the raw
    text as the summary rather than failing the entire pipeline.
"""

from __future__ import annotations
import json
import re

from inference.schemas import ExplanationResult, DecisionResult


class ExplanationValidationError(Exception):
    """Raised when PriorAuthLM output cannot be decoded/validated."""
    pass


# ---------------------------------------------------------------------------
# Step 1: Decode raw text -> JSON
# ---------------------------------------------------------------------------

def _extract_json_start(raw_text: str) -> str:
    """
    Return the substring of raw_text starting at the first '{'.

    We deliberately do NOT slice to the last '}' anymore — raw_decode()
    will find the first complete, valid JSON object and simply ignore
    whatever comes after it.
    """
    fenced = re.search(r"```(?:json)?\s*(\{.*)", raw_text, re.DOTALL)
    if fenced:
        return fenced.group(1)

    start = raw_text.find("{")
    if start == -1:
        raise ExplanationValidationError("No JSON object found in PriorAuthLM output.")

    return raw_text[start:]


def decode_raw_output(raw_text: str) -> dict:
    """
    Decode PriorAuthLM's raw text into a Python dict.

    Uses raw_decode() so trailing text/extra JSON after the first valid
    object does not cause a failure - only the first object is used.

    Raises
    ------
    ExplanationValidationError
        If no JSON object is found, or the first object is malformed.
    """
    json_block = _extract_json_start(raw_text)

    decoder = json.JSONDecoder()
    try:
        parsed, _end_index = decoder.raw_decode(json_block)
    except json.JSONDecodeError as exc:
        raise ExplanationValidationError(f"Malformed JSON from PriorAuthLM: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ExplanationValidationError("Decoded JSON is not an object.")

    return parsed


# ---------------------------------------------------------------------------
# Step 2: Schema validation -> ExplanationResult
# ---------------------------------------------------------------------------

# Accepted alternate field names for "summary", in priority order.
# This PriorAuthLM adapter was observed (Phase 9 testing) to consistently
# use "reasoning" instead of "summary" — this is real, repeatable model
# behavior, not a one-off glitch, so the decoder accepts it explicitly
# rather than forcing every prompt/model change to chase an assumption.
_SUMMARY_FIELD_ALIASES = ["summary", "reasoning", "recommendation_summary", "explanation"]

# Accepted alternate field names for "reasons".
_REASONS_FIELD_ALIASES = ["reasons", "reason_list"]


def _resolve_summary(parsed: dict) -> str | None:
    for field in _SUMMARY_FIELD_ALIASES:
        value = parsed.get(field)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _resolve_reasons(parsed: dict) -> list[str]:
    for field in _REASONS_FIELD_ALIASES:
        value = parsed.get(field)
        if isinstance(value, list):
            return value
    return []


def validate_explanation_schema(parsed: dict) -> ExplanationResult:
    """
    Validate the decoded dict against the ExplanationResult schema.

    A "summary"-equivalent field is required (see _SUMMARY_FIELD_ALIASES
    for accepted names). "reasons" is optional and defaults to [].

    Raises
    ------
    ExplanationValidationError
        If no usable summary field is present, or fields are the wrong type.
    """
    summary = _resolve_summary(parsed)
    if summary is None:
        raise ExplanationValidationError(
            f"Missing required field: none of {_SUMMARY_FIELD_ALIASES} found in output."
        )

    reasons = _resolve_reasons(parsed)

    try:
        return ExplanationResult(
            summary=summary,
            reasons=reasons,
        )
    except Exception as exc:
        raise ExplanationValidationError(f"Explanation failed schema validation: {exc}") from exc


# ---------------------------------------------------------------------------
# Step 3: Guard against hallucinated decision changes
# ---------------------------------------------------------------------------

def check_no_decision_override(parsed: dict, decision: DecisionResult) -> None:
    """
    Guard against PriorAuthLM hallucinating a different decision than the
    one already made by the Decision Aggregator.

    Raises
    ------
    ExplanationValidationError
        If PriorAuthLM's output claims a different decision.
    """
    claimed_decision = parsed.get("decision") or parsed.get("recommendation")
    if claimed_decision is not None and claimed_decision != decision.decision:
        raise ExplanationValidationError(
            f"PriorAuthLM output contains a hallucinated decision override: "
            f"expected '{decision.decision}', got '{claimed_decision}'."
        )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def decode_and_validate(raw_text: str, decision: DecisionResult) -> ExplanationResult:
    """
    Full decode + validate pipeline for PriorAuthLM output.

    If no JSON object is present at all, falls back to using the raw text
    itself as the summary rather than failing the pipeline outright.

    Parameters
    ----------
    raw_text : str
        Raw text returned by PriorAuthLM.generate().
    decision : DecisionResult
        The already-determined decision, used to guard against overrides.

    Returns
    -------
    ExplanationResult
    """
    try:
        parsed = decode_raw_output(raw_text)
    except ExplanationValidationError as exc:
        if "No JSON object found" in str(exc):
            # Graceful degradation: use the raw text as the summary.
            cleaned = raw_text.strip()
            if not cleaned:
                raise
            return ExplanationResult(summary=cleaned, reasons=[])
        raise

    check_no_decision_override(parsed, decision)
    return validate_explanation_schema(parsed)