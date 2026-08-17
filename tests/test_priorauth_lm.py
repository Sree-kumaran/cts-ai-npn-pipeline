"""
Phase 7 — Tests for PriorAuthLM Standalone Inference.

These tests require the actual model + adapter files to be present at
models/priorauthlm/, and will download/load the base model on first run.
They are marked slow and skipped automatically if the adapter is missing.

Run with: python -m pytest tests/test_priorauth_lm.py -v
"""

from pathlib import Path
import pytest

from inference.priorauth_lm import PriorAuthLM, PriorAuthLMResponse, DEFAULT_ADAPTER_PATH


ADAPTER_AVAILABLE = (DEFAULT_ADAPTER_PATH / "adapter_config.json").exists()

pytestmark = pytest.mark.skipif(
    not ADAPTER_AVAILABLE,
    reason="PriorAuthLM adapter files not found at models/priorauthlm/",
)


@pytest.fixture(scope="module")
def loaded_model():
    model = PriorAuthLM()
    model.load()
    return model


def test_read_base_model_name_does_not_invent_a_path():
    model = PriorAuthLM()
    base_name = model._read_base_model_name()

    assert isinstance(base_name, str)
    assert len(base_name) > 0


def test_model_loads_without_error(loaded_model):
    assert loaded_model._model is not None
    assert loaded_model._tokenizer is not None


def test_generate_returns_response_object(loaded_model):
    prompt = (
        "Explain the following decision: PEND_NURSE_REVIEW. "
        "Reason: Required clinical documentation is missing. "
        "Respond in JSON with keys 'summary' and 'reasons'."
    )
    response = loaded_model.generate(prompt, max_new_tokens=128)

    assert isinstance(response, PriorAuthLMResponse)
    assert isinstance(response.raw_text, str)
    assert len(response.raw_text) > 0


def test_generate_response_latency_is_recorded(loaded_model):
    prompt = "Explain the decision: APPROVE. Reason: All required fields present."
    response = loaded_model.generate(prompt, max_new_tokens=64)

    assert response.latency_seconds > 0


def test_generate_raises_if_model_not_loaded():
    model = PriorAuthLM()  # .load() never called
    with pytest.raises(RuntimeError, match="Model not loaded"):
        model.generate("some prompt")


def test_generate_is_deterministic_with_greedy_decoding(loaded_model):
    """decision consistency check: same prompt -> same output, since do_sample=False."""
    prompt = "Explain the decision: APPROVE. Reason: All required fields present."
    response_1 = loaded_model.generate(prompt, max_new_tokens=64)
    response_2 = loaded_model.generate(prompt, max_new_tokens=64)

    assert response_1.raw_text == response_2.raw_text