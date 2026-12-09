#!/bin/bash
# Multi-judge capacity pilot: run the per-domain synonym-capacity pilot under SEVERAL
# LLM judges to test judge-invariance (does per-domain capacity hold across models, or
# is it an artifact of one judge?). Writes cell_weights_<model>.json per judge.
# Submit: sbatch ada/run_capacity_multijudge.sh   (or run the loop on an interactive node)
#SBATCH --job-name=mcc-multijudge
#SBATCH --partition=u22
#SBATCH --gres=gpu:4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=multijudge_%j.out
#SBATCH --error=multijudge_%j.out

source /etc/profile.d/modules.sh 2>/dev/null || source /usr/share/lmod/lmod/init/bash
module purge
module load u22/python/3.12.15 u22/cuda/12.4 u22/cudnn/9.7.0-cuda-12.8
unset PYTHONHOME PYTHONPATH
source ~/mcc-env/bin/activate
export HF_HOME=$HOME/hf-cache NLTK_DATA=$HOME/nltk_data HF_HUB_OFFLINE=1
# Repo lives at a fixed path on shared home. Do NOT use SLURM_SUBMIT_DIR: in an
# interactive salloc it points at wherever salloc was launched ($HOME), not the repo,
# which breaks `python -m mcc.*` with ModuleNotFoundError.
cd "$HOME/mcp-covert-channel" || { echo "repo not found at $HOME/mcp-covert-channel"; exit 1; }

# EDIT to the judge models you have under ~/hf-manual (same ones as the epsilon runs).
# Any path that doesn't exist is skipped with a warning.
MODELS=(
    /home2/rishit.nanda/hf-manual/Qwen2.5-7B-Instruct
    /home2/rishit.nanda/hf-manual/Mistral-7B-Instruct-v0.2
    /home2/rishit.nanda/hf-manual/Llama-3.1-8B-Instruct
)

# FORCE=1 re-runs even judges whose output already exists.
for M in "${MODELS[@]}"; do
    if [ ! -d "$M" ]; then echo "SKIP (not found): $M"; continue; fi
    name=$(basename "$M")
    out="data/benchmark/cell_weights_${name}.json"
    if [ -s "$out" ] && [ "${FORCE:-0}" != "1" ]; then
        echo "SKIP (already done, set FORCE=1 to redo): $out"; continue
    fi
    echo "=== judge: $name ==="
    python -m mcc.capacity_pilot data/corpus_pilot.jsonl --backend transformers \
        --model "$M" \
        --shield-config data/defenses/mcp-shield/shield_config.json \
        --sample-per-domain 200 --seed 0 \
        --out "$out"
done
echo "done -> data/benchmark/cell_weights_*.json"
