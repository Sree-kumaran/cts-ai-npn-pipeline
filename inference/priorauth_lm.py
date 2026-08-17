"""
Phase 7 — PriorAuthLM Standalone Inference.

Loads PriorAuthLM (base model + PEFT/LoRA adapter) and runs inference on a
prompt built by the Prompt Generator (Phase 6).

IMPORTANT:
PriorAuthLM only EXPLAINS the already-determined decision. It never makes
or overrides the decision itself. That enforcement lives in the Decoder +
Validator (Phase 8) and Decision Aggregator (Phase 4).

The base model path is NOT hard-coded here — it is read directly from the
adapter's own adapter_config.json ("base_model_name_or_path"), so nothing
about the model is invented or guessed.
"""

from __future__ import annotations
import json
import time
from pathlib import Path
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


DEFAULT_ADAPTER_PATH = Path("models/priorauthlm")


@dataclass
class PriorAuthLMResponse:
    """Raw output of a PriorAuthLM inference call."""
    raw_text: str
    latency_seconds: float


class PriorAuthLM:
    """Wraps the base model + PEFT adapter for standalone inference."""

    def __init__(self, adapter_path: Path | str = DEFAULT_ADAPTER_PATH):
        self.adapter_path = Path(adapter_path)
        self._model = None
        self._tokenizer = None
        self._base_model_name: str | None = None

    def _read_base_model_name(self) -> str:
        """Read base_model_name_or_path from the adapter's own config."""
        config_file = self.adapter_path / "adapter_config.json"
        if not config_file.exists():
            raise FileNotFoundError(f"adapter_config.json not found at {config_file}")

        with open(config_file, "r", encoding="utf-8") as f:
            config = json.load(f)

        base_model_name = config.get("base_model_name_or_path")
        if not base_model_name:
            raise ValueError(
                "adapter_config.json does not contain 'base_model_name_or_path'."
            )
        return base_model_name

    def load(self) -> None:
        """Load tokenizer, base model, and apply the PEFT adapter."""
        if self._model is not None:
            return  # already loaded

        self._base_model_name = self._read_base_model_name()

        self._tokenizer = AutoTokenizer.from_pretrained(str(self.adapter_path))

        base_model = AutoModelForCausalLM.from_pretrained(
            self._base_model_name,
            torch_dtype=torch.float32,
        )

        self._model = PeftModel.from_pretrained(base_model, str(self.adapter_path))
        self._model.eval()

    def generate(self, prompt: str, max_new_tokens: int = 512) -> PriorAuthLMResponse:
        """
        Run inference on a single prompt.

        Parameters
        ----------
        prompt : str
            Output of build_prompt() from Phase 6.
        max_new_tokens : int

        Returns
        -------
        PriorAuthLMResponse
        """
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("Model not loaded. Call .load() first.")

        inputs = self._tokenizer(prompt, return_tensors="pt")

        start = time.perf_counter()
        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        latency = time.perf_counter() - start

        generated_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        raw_text = self._tokenizer.decode(generated_ids, skip_special_tokens=True)

        return PriorAuthLMResponse(raw_text=raw_text, latency_seconds=latency)