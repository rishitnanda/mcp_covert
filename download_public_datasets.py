import json
import os

try:
    from datasets import load_dataset
except ImportError:
    print("Please install datasets: pip install datasets")
    exit(1)

print("Downloading Stego Collusion Detection v3...")
os.makedirs("data/theoretical/collusion", exist_ok=True)
ds = load_dataset("Complementarity/steganographic-collusion-detection", split="train")
with open("data/theoretical/collusion/collusion.jsonl", "w") as f:
    for row in ds:
        f.write(json.dumps(row) + "\n")
print(f"Saved {len(ds)} rows to data/theoretical/collusion/collusion.jsonl")

print("\nNote: StegoBench is gated on HuggingFace. You must request access at:")
print("https://huggingface.co/datasets/Poseidon-Research/stego-bench")
print("Then download the synonym JSONL files into data/theoretical/stegobench/")

print("\nNote: LLM Seeds data can be cloned from GitHub:")
print("https://github.com/UzL-ITS/Hidden-Communication-via-LLM-Seeds")
print("And placed into data/theoretical/llm-seeds/")
