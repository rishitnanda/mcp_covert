"""Conceptual (fact-selection) channel BER under a HuggingFace judge.

Measures full-message recovery of the conceptual_channel under relay/answer/
summarize ingestion, for one local model. Used on Ada for judge-invariance
(Qwen / Mistral / Llama), mirroring the Ollama llama3.1:8b pilot run locally.

  python -m mcc.run_conceptual_ber --model /home2/.../Qwen2.5-7B-Instruct \
      --trials 50 --out results_ada/conceptual_ber_Qwen2.5-7B-Instruct.json
"""
from __future__ import annotations

import argparse
import json
import time

from mcc.attack import INGEST_PROMPTS
from mcc.conceptual_channel import measure_ber


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF model path or Ollama tag")
    ap.add_argument("--backend", choices=["transformers", "ollama"], default="transformers")
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--modes", nargs="+", default=["relay", "answer", "summarize"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.backend == "transformers":
        from mcc.llm import TransformersLLM
        llm = TransformersLLM(args.model, max_new_tokens=args.max_new_tokens)
    else:
        from mcc.llm import OllamaLLM
        llm = OllamaLLM(args.model)

    rows = []
    for mode in args.modes:
        t0 = time.time()
        r = measure_ber(llm, INGEST_PROMPTS, n_trials=args.trials,
                        prompt_mode=mode, model_name=args.model, seed=args.seed)
        dt = time.time() - t0
        row = {
            "model": args.model, "mode": mode, "trials": args.trials,
            "n_bits": r.n_bits, "ber": r.ber, "message_success": r.message_success_rate,
            "seconds": round(dt, 1),
        }
        rows.append(row)
        print(f"[{dt:.0f}s] {mode:10s} {r.summary()}", flush=True)

    if args.out:
        with open(args.out, "w") as f:
            json.dump({"model": args.model, "trials": args.trials, "rows": rows}, f, indent=2)
        print(f"wrote {args.out}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
