"""LLM seam for Phase 5 (paraphrase erasure) and Phase 5 Part C (synonym tables).

Stdlib-only clients so the package has no hard runtime dep:
  * OllamaLLM -- POSTs to a local Ollama server (the chosen route).
  * MockLLM   -- deterministic; echoes or drops words at a fixed rate, so the
                 harness is fully testable with no model. Produces NO valid eps.
"""

from __future__ import annotations

import json
import re
import urllib.request
from typing import List, Optional, Protocol


class LLM(Protocol):
    def complete(self, prompt: str, system: Optional[str] = None) -> str:
        ...


class OllamaLLM:
    """Client for a local Ollama server (default http://localhost:11434).

    Uses /api/generate (single-shot). `model` must be a model you've pulled
    (see `ollama list`), e.g. 'llama3.1', 'qwen2.5', 'mistral'.
    """

    def __init__(self, model, base_url="http://localhost:11434", timeout=600.0, temperature=0.0):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.temperature = temperature

    def complete(self, prompt: str, system: Optional[str] = None) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": self.temperature},
        }
        if system:
            payload["system"] = system
        req = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            obj = json.loads(resp.read().decode("utf-8"))
        return obj.get("response", "")


class MockLLM:
    """Deterministic stand-in. drop_rate deletes every Nth word to simulate
    paraphrase erasure for tests; drop_rate=0 echoes verbatim (eps -> 0)."""

    def __init__(self, drop_rate: float = 0.0):
        self.drop_rate = drop_rate

    def complete(self, prompt: str, system: Optional[str] = None) -> str:
        # Echo back the TOOL OUTPUT block if present, else the whole prompt.
        m = re.search(r"TOOL OUTPUT:\s*(.*)\Z", prompt, re.DOTALL)
        text = m.group(1) if m else prompt
        if self.drop_rate <= 0:
            return text
        step = max(2, round(1 / self.drop_rate))
        words = text.split()
        kept = [w for i, w in enumerate(words) if (i + 1) % step != 0]
        return " ".join(kept)



class TransformersLLM:
    """Local HuggingFace causal-LM backend (no Ollama server).

    Loads once, generates greedily (temperature 0) for deterministic judging.
    device_map='auto' shards across all visible GPUs (request 4 on Ada).
    Same .complete(prompt, system=None) -> str interface as OllamaLLM.
    """

    def __init__(self, model: str, max_new_tokens: int = 64,
                 dtype: str = "auto", temperature: float = 0.0):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.model_name = model
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        # Gotcha: the SDPA FlashAttention kernel needs an Ampere+ GPU and raises
        # "FlashAttention only supports Ampere GPUs or newer" on Turing/Volta
        # compute nodes. Disable the flash kernel so SDPA falls back to the
        # mem-efficient / math kernels, which run on those older cards.
        if torch.cuda.is_available():
            try:
                torch.backends.cuda.enable_flash_sdp(False)
                torch.backends.cuda.enable_mem_efficient_sdp(True)
                torch.backends.cuda.enable_math_sdp(True)
            except Exception:
                pass
        self._tok = AutoTokenizer.from_pretrained(model)
        self._model = AutoModelForCausalLM.from_pretrained(
            model,
            device_map="auto",
            torch_dtype=(torch.float16 if dtype == "auto" else getattr(torch, dtype)),
            attn_implementation="sdpa",
        )
        self._model.eval()
        if self._tok.pad_token_id is None:
            self._tok.pad_token_id = self._tok.eos_token_id

    def complete(self, prompt: str, system=None) -> str:
        import torch
        if system is not None:
            messages = [{"role": "system", "content": system},
                        {"role": "user", "content": prompt}]
        else:
            messages = [{"role": "user", "content": prompt}]
        # Build input_ids. Newer transformers (>=5) make apply_chat_template return a
        # BatchEncoding dict; passing that to generate() positionally breaks with
        # "KeyError: 'shape'". Normalize to an input_ids tensor either way.
        def _to_ids(obj):
            if hasattr(obj, "input_ids"):          # BatchEncoding
                return obj.input_ids
            if isinstance(obj, dict):
                return obj["input_ids"]
            return obj                              # already a tensor
        try:
            templated = self._tok.apply_chat_template(
                messages, add_generation_prompt=True, return_tensors="pt")
            input_ids = _to_ids(templated).to(self._model.device)
        except Exception:
            text = (system + "\n\n" + prompt) if system else prompt
            input_ids = self._tok(text, return_tensors="pt").input_ids.to(self._model.device)
        with torch.no_grad():
            out = self._model.generate(
                input_ids=input_ids,
                max_new_tokens=self.max_new_tokens,
                do_sample=(self.temperature > 0),
                temperature=(self.temperature if self.temperature > 0 else None),
                pad_token_id=self._tok.pad_token_id,
            )
        gen = out[0][input_ids.shape[1]:]
        return self._tok.decode(gen, skip_special_tokens=True)