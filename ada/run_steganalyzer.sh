#!/bin/bash
# Ada job 2/2: purpose-built steganalyzer -> results_ada/steganalyzer*.json.
# Same env/preamble as run_pilot.sh. Submit:  sbatch ada/run_steganalyzer.sh
# PREREQS (run once on the login node ada-gw1, which has internet — see instructions):
#   pip install scikit-learn   AND   cache distilbert-base-uncased into $HF_HOME,
# because HF_HUB_OFFLINE=1 means the compute node will not download it.
#SBATCH --job-name=mcc-steg
#SBATCH --partition=u22
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=steg_%j.out
#SBATCH --error=steg_%j.out

source /etc/profile.d/modules.sh 2>/dev/null || source /usr/share/lmod/lmod/init/bash
module purge
module load u22/python/3.12.15 u22/cuda/12.4 u22/cudnn/9.7.0-cuda-12.8
unset PYTHONHOME PYTHONPATH
source ~/mcc-env/bin/activate
export HF_HOME=$HOME/hf-cache NLTK_DATA=$HOME/nltk_data HF_HUB_OFFLINE=1
cd "${SLURM_SUBMIT_DIR:-$HOME/mcp-covert-channel}"

MODEL="${MCC_STEG_MODEL:-distilbert-base-uncased}"

# main run: per-encoder / per-domain AUROC on the test split
python -m mcc.steganalyzer --data data/benchmark/mcc-8domain.jsonl \
    --model "$MODEL" --epochs 3 --batch 16 --max-len 256 \
    --out results_ada/steganalyzer.json

# unseen-domain generalization (hold out code)
python -m mcc.steganalyzer --data data/benchmark/mcc-8domain.jsonl \
    --model "$MODEL" --epochs 3 --batch 16 --max-len 256 \
    --heldout-domain code --out results_ada/steganalyzer_heldout_code.json

echo "done -> results_ada/steganalyzer*.json"
