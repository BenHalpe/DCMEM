#!/bin/bash
#SBATCH --job-name=dcmem_cubicc_eval
#SBATCH --account=gpu-research
#SBATCH --partition=gpu-amar
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

# ============================================================
# Usage:
#   sbatch DCMEM/run_eval_cubicc.sh --checkpoint data/runs/1.0/image/CUBICC_dropA0.1_dropB0.1/0/model.rar
#   sbatch DCMEM/run_eval_cubicc.sh --checkpoint path/to/model.rar \
#          --ws_a_values 0 0.5 1.0 2.0 --ws_b_values 0 0.5 1.0 1.5
#
#   All args forwarded to eval_CUBICC.py.
#   Defaults: ws_a_values=[0,0.5,1,2], ws_b_values=[0,0.5,1,1.5]
# ============================================================

source /data/disk1/home/cs_amarlab/users/benh/miniconda3/etc/profile.d/conda.sh
conda activate dcmem

cd /data/disk1/home/cs_amarlab/users/benh/CFGInspiredMultimodalDisentanglement/DCMEM

FREE_GPU=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits \
    | awk -F', ' '$2 < 500 && $3 < 5 {print $1}' \
    | head -n 1)
if [ -z "$FREE_GPU" ]; then
    echo "ERROR: no free GPU found"
    nvidia-smi
    exit 1
fi
export CUDA_VISIBLE_DEVICES="$FREE_GPU"

TIMESTAMP=$(date +%m%d_%H%M%S)
LOG_DIR="../slurm_logs/dcmem_cubicc_eval_${TIMESTAMP}_job${SLURM_JOB_ID}"
mkdir -p "$LOG_DIR"

exec > "$LOG_DIR/stdout.log" 2> "$LOG_DIR/stderr.log"

echo "Job ID: $SLURM_JOB_ID"
echo "Start time: $(date)"
echo "Node: $SLURM_NODELIST"
echo "GPU: $FREE_GPU ($(nvidia-smi --query-gpu=name --format=csv,noheader -i $FREE_GPU))"
echo "Args: $@"
echo ""

python eval_CUBICC.py "$@"

EXIT_CODE=$?
echo ""
echo "Exit code: $EXIT_CODE"
echo "End time: $(date)"
exit $EXIT_CODE
