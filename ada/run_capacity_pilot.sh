#!/bin/bash
# Ada job 1/2: per-domain synonym-capacity pilot (fp Qwen judge) -> cell_weights.json.
# Uses the same env/preamble as run_pilot.sh. Submit:  sbatch ada/run_capacity_pilot.sh
#SBATCH --job-name=mcc-cap-pilot
#SBATCH --partition=u22
#SBATCH --gres=gpu:4
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=cap_pilot_%j.out
#SBATCH --error=cap_pilot_%j.out

source /etc/profile.d/modules.sh 2>/dev/null || source /usr/share/lmod/lmod/init/bash
module purge
module load u22/python/3.12.15 u22/cuda/12.4 u22/cudnn/9.7.0-cuda-12.8
unset PYTHONHOME PYTHONPATH
source ~/mcc-env/bin/activate
export HF_HOME=$HOME/hf-cache NLTK_DATA=$HOME/nltk_data HF_HUB_OFFLINE=1
cd "${SLURM_SUBMIT_DIR:-$HOME/mcp-covert-channel}"

python -m mcc.capacity_pilot data/corpus_pilot.jsonl --backend transformers \
    --model /home2/rishit.nanda/hf-manual/Qwen2.5-7B-Instruct \
    --shield-config data/defenses/mcp-shield/shield_config.json \
    --sample-per-domain 200 --seed 0 \
    --out data/benchmark/cell_weights.json

echo "done -> data/benchmark/cell_weights.json"
