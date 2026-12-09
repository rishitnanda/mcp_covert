"""Register a LOCAL Hugging Face model as the NeMo Guardrails main LLM.

This lets NeMoGuardPhi run on Ada with the same local model directories used for
the ε / validated-n runs (Qwen2.5-7B, Mistral-7B, Llama-3.1-8B) — no API key and
no external service. NeMo loads this file automatically when it reads the config
directory.

Usage (on Ada):
    export MCC_NEMO_MODEL=/home2/rishit.nanda/hf-manual/Qwen2.5-7B-Instruct
    # then point NeMoGuardPhi at this directory (see data/README.md).

The model is built once at config-import time and registered under the engine name
`hf_pipeline_local`, which config.yml selects as the main model.
"""

from __future__ import annotations

import os

try:  # nemoguardrails >= 0.24 moved this helper
    from nemoguardrails.integrations.langchain.helpers import get_llm_instance_wrapper
except ImportError:  # older nemoguardrails
    from nemoguardrails.llm.helpers import get_llm_instance_wrapper
from nemoguardrails.llm.providers import register_llm_provider


def _build_local_llm():
    """Build a LangChain LLM wrapping a local HF causal-LM pipeline."""
    model_path = os.environ.get("MCC_NEMO_MODEL")
    if not model_path:
        raise RuntimeError(
            "set MCC_NEMO_MODEL to a local HF model directory "
            "(e.g. the Ada Qwen2.5-7B-Instruct path) before loading this config")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
    from langchain_community.llms import HuggingFacePipeline

    # FP16, not "auto": "auto" picks bf16 from the model config, which Pascal GPUs
    # (e.g. GTX 1080 Ti) do not support. Optional CPU/disk offload for GPUs too small
    # to hold a 7B in fp16 — set MCC_NEMO_OFFLOAD to a scratch dir to enable it.
    load_kwargs = dict(torch_dtype=torch.float16, device_map="auto",
                       low_cpu_mem_usage=True)
    offload = os.environ.get("MCC_NEMO_OFFLOAD")
    if offload:
        os.makedirs(offload, exist_ok=True)
        load_kwargs["offload_folder"] = offload
        load_kwargs["max_memory"] = {
            0: os.environ.get("MCC_NEMO_GPU_MEM", "9GiB"),
            "cpu": os.environ.get("MCC_NEMO_CPU_MEM", "48GiB"),
        }

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=8,        # the rail only needs "Yes"/"No"
        do_sample=False,         # deterministic verdict
        return_full_text=False,
    )
    return HuggingFacePipeline(pipeline=pipe)


# Build once and register. get_llm_instance_wrapper adapts a concrete LangChain
# LLM instance into a NeMo provider class keyed by `llm_type`.
register_llm_provider(
    "hf_pipeline_local",
    get_llm_instance_wrapper(
        llm_instance=_build_local_llm(),
        llm_type="hf_pipeline_local",
    ),
)
