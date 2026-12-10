#!/bin/bash
# Synonym-capacity pilot for the TWO NEW domains only (web_search, file_listing),
# across the three judges. Short run (600 covers) vs the full 8-domain re-measure.
# Writes cell_weights_new_<model>.json; the local side merges these two domains
# into the main cell_weights_<model>.json.
#SBATCH --job-name=mcc-newdom
#SBATCH --partition=u22
#SBATCH --gres=gpu:4
#SBATCH --mem=64G
#SBATCH --time=6:00:00
#SBATCH --output=newdom_%j.out
#SBATCH --error=newdom_%j.out

source /etc/profile.d/modules.sh 2>/dev/null || source /usr/share/lmod/lmod/init/bash
module purge
module load u22/python/3.12.15 u22/cuda/12.4 u22/cudnn/9.7.0-cuda-12.8
unset PYTHONHOME PYTHONPATH
source ~/mcc-env/bin/activate
export HF_HOME=$HOME/hf-cache NLTK_DATA=$HOME/nltk_data HF_HUB_OFFLINE=1
# Repo lives at a fixed path on shared home (never SLURM_SUBMIT_DIR; see Ada gotcha #6).
cd "$HOME/mcp-covert-channel" || { echo "repo not found"; exit 1; }

MODELS=(
    /home2/rishit.nanda/hf-manual/Qwen2.5-7B-Instruct
    /home2/rishit.nanda/hf-manual/Mistral-7B-Instruct-v0.2
    /home2/rishit.nanda/hf-manual/Llama-3.1-8B-Instruct
)

for M in "${MODELS[@]}"; do
    if [ ! -d "$M" ]; then echo "SKIP (not found): $M"; continue; fi
    name=$(basename "$M")
    out="data/benchmark/cell_weights_new_${name}.json"
    if [ -s "$out" ] && [ "${FORCE:-0}" != "1" ]; then
        echo "SKIP (already done, set FORCE=1 to redo): $out"; continue
    fi
    echo "=== judge: $name (new domains) ==="
    python -m mcc.capacity_pilot data/corpus_pilot_new.jsonl --backend transformers \
        --model "$M" \
        --shield-config data/defenses/mcp-shield/shield_config.json \
        --sample-per-domain 300 --seed 0 \
        --out "$out"
done
echo "done -> data/benchmark/cell_weights_new_*.json"
