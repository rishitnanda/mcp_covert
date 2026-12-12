#!/bin/bash
# Slot count + approval rate per judge (fills the n/r cells of the judge table).
# Runs mcc.validate_n on the SAME sample (corpus_pilot, seed 0, 200) under each judge, so
# Qwen, Mistral and Llama are directly comparable. Output: results_ada/validate_n_<model>.txt
# Prefer an interactive node: run `bash ada/run_validate_n_multijudge.sh` inside salloc/tmux.
#SBATCH --job-name=mcc-validate-n
#SBATCH --partition=u22
#SBATCH --gres=gpu:4
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --nodelist=gnode046
#SBATCH --output=validate_n_%j.out
#SBATCH --error=validate_n_%j.out

source /etc/profile.d/modules.sh 2>/dev/null || source /usr/share/lmod/lmod/init/bash
module purge
module load u22/python/3.12.15 u22/cuda/12.4 u22/cudnn/9.7.0-cuda-12.8
unset PYTHONHOME PYTHONPATH
source ~/mcc-env/bin/activate
export HF_HOME=$HOME/hf-cache NLTK_DATA=$HOME/nltk_data HF_HUB_OFFLINE=1
# Mixed GPU nodes (gotchas 7/8): uncomment and set healthy Turing indices if needed.
# export CUDA_VISIBLE_DEVICES=0,1
cd "$HOME/mcp-covert-channel" || { echo "repo not found"; exit 1; }
mkdir -p results_ada

# Gotcha 1: python needs GLIBC 2.35, only on compute nodes. Refuse to run on the login node.
if ! python -c "pass" 2>/dev/null; then
    echo "python failed to start: you are on the login node (GLIBC too old)."
    echo "Run inside an interactive node: salloc --partition=u22 --gres=gpu:4 --mem=64G --cpus-per-task=8 --time=06:00:00"
    exit 1
fi
set -o pipefail

for M in Qwen2.5-7B-Instruct Mistral-7B-Instruct-v0.2 Llama-3.1-8B-Instruct; do
    P=/home2/rishit.nanda/hf-manual/$M
    out="results_ada/validate_n_${M}.txt"
    if [ ! -d "$P" ]; then echo "SKIP (not found): $P"; continue; fi
    if [ -s "$out" ] && [ "${FORCE:-0}" != "1" ]; then echo "SKIP (done): $out"; continue; fi
    echo "=== $M ==="
    python -m mcc.validate_n data/corpus_pilot.jsonl --backend transformers \
        --model "$P" \
        --shield-config data/defenses/mcp-shield/shield_config.json \
        --sample 200 --seed 0 \
        --max-cand-per-slot 4 --max-slots-per-response 40 2>&1 | tee "$out.tmp" \
        && mv "$out.tmp" "$out" || { echo "FAILED: $M"; rm -f "$out.tmp"; }
done
echo "done -> results_ada/validate_n_*.txt"
