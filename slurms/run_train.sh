#!/bin/bash
#SBATCH --job-name=last_token
#SBATCH --output=./job_out_err/%x_%A_%a.out
#SBATCH --error=./job_out_err/%x_%A_%a.err
#SBATCH --constraint=a100
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1                 # ↑ Mets 4 pour un 70B shardé
#SBATCH --cpus-per-task=8
#SBATCH --time=20:00:00
#SBATCH --hint=nomultithread
#SBATCH --account=<PROJECT_ACCOUNT>          # <-- anonymisé
#SBATCH --mail-user=<YOUR_EMAIL>             # <-- anonymisé
#SBATCH --mail-type=ALL
#SBATCH --array=0-29%30               # ← ajuster après avoir défini les combos

set -euo pipefail
mkdir -p job_out_err

# ========= ÉDITABLE =========
# Datasets attendus dans processed-datasets/<task>/{prepared.parquet,label2id.json}
TASKS=(PubMed_20k_RCT)

# BERT (compatibles train.py base/syner)
MODELS=(
      bert-base-uncased
      roberta-base
      deberta-base
      albert-base-v2
      distilbert-base-uncased
)

# Seeds
SEEDS=(1 2)

# exp_name PAR MODÈLE (obligatoire)
declare -A EXP_NAME_BY_MODEL=(
  ["bert-base-uncased"]="bert-base-uncased"
  ["roberta-base"]="roberta-base"
  ["deberta-base"]="deberta-base"
  ["albert-base-v2"]="albert-base-v2"
  ["distilbert-base-uncased"]="distilbert-base-uncased"
)

# LLMs à balayer
LLM_NAMES=(
  mistralai/Mistral-7B-v0.3
  Qwen/Qwen2-3B
  meta-llama/Meta-Llama-3-8B
)

# Alias PAR LLM (obligatoire, comme EXP_NAME_BY_MODEL)
declare -A LLM_ALIAS_BY_NAME=(
  ["mistralai/Mistral-7B-v0.3"]="Mistral-7B-v0.3"
  ["Qwen/Qwen3-8B"]="Qwen3-8B"
  ["meta-llama/Meta-Llama-3-8B"]="Meta-Llama-3-8B"
)

# Hyperparams
EPOCHS=5
BATCH_SIZE=32
MAX_LEN=128
OUTPUT_DIR="outputs"
FAST_DEV_RUN=false          # met à false pour l’entraînement complet
PADDING="cls"

# Environnement
CONDA_ENV=env_hard
ANACONDA_MOD=anaconda-py3/2024.06

# Miroir HF local utilisé par train.py via $DSDIR/HuggingFace_Models
export DSDIR=${DSDIR:-/lustre/fsmisc/dataset}   # OK (pas perso)
# ============================


# ---- ENV / Modules ----
module purge
module load "${ANACONDA_MOD}"
conda activate "${CONDA_ENV}"

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export TOKENIZERS_PARALLELISM=false
export TRANSFORMERS_NO_ADVISORY_WARNINGS=1
export HF_HUB_DISABLE_TELEMETRY=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_DEBUG=INFO
export NCCL_ASYNC_ERROR_HANDLING=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== Node: $(hostname) ==="
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-<unset>}"
nvidia-smi || true
python -V

# ---- Construire les combos (task | model | llm | seed) ----
COMBOS=()
for task in "${TASKS[@]}"; do
  for model in "${MODELS[@]}"; do
    for llm in "${LLM_NAMES[@]}"; do
      for seed in "${SEEDS[@]}"; do
        COMBOS+=("$task|$model|$llm|$seed")
      done
    done
  done
done
TOTAL=${#COMBOS[@]}
echo "TOTAL COMBOS: $TOTAL"

# ---- Gérer l'array ----
if (( SLURM_ARRAY_TASK_ID >= TOTAL )); then
  echo "Index ${SLURM_ARRAY_TASK_ID} > TOTAL ${TOTAL} → rien à faire."
  exit 0
fi

IFS='|' read -r TASK MODEL_NAME LLM_NAME SEED <<< "${COMBOS[$SLURM_ARRAY_TASK_ID]}"

# ---- Vérifs exp_name & alias ----
if [[ -z "${EXP_NAME_BY_MODEL[$MODEL_NAME]+x}" ]]; then
  echo "⛔ Aucun exp_name défini pour MODEL='$MODEL_NAME' dans EXP_NAME_BY_MODEL"
  exit 2
fi
EXP_NAME="${EXP_NAME_BY_MODEL[$MODEL_NAME]}"

if [[ -z "${LLM_ALIAS_BY_NAME[$LLM_NAME]+x}" ]]; then
  echo "⛔ Aucun alias défini pour LLM='$LLM_NAME' dans LLM_ALIAS_BY_NAME"
  exit 2
fi
LLM_ALIAS="${LLM_ALIAS_BY_NAME[$LLM_NAME]}"

# ---- Données ----
DATA_PATH="./processed-datasets/${TASK}/prepared.parquet"
LABEL_MAP="./processed-datasets/${TASK}/label2id.json"
if [[ ! -f "$DATA_PATH" || ! -f "$LABEL_MAP" ]]; then
  echo "⛔ Données absentes pour task='$TASK'"
  echo "   $DATA_PATH"
  echo "   $LABEL_MAP"
  exit 1
fi

echo "▶ combo #$SLURM_ARRAY_TASK_ID/$TOTAL → task=$TASK | bert=$MODEL_NAME | llm=$LLM_NAME | alias=$LLM_ALIAS | seed=$SEED | exp=$EXP_NAME"
echo "   output: ${OUTPUT_DIR}/${TASK}/${EXP_NAME}/${LLM_ALIAS}/seed-${SEED}"

# ---- TRAIN ----
ARGS_COMMON=(
  --task_name "$TASK"
  --exp_name "$EXP_NAME"
  --model_name "$MODEL_NAME"
  --data_path "$DATA_PATH"
  --label_map "$LABEL_MAP"
  --epochs "$EPOCHS"
  --batch_size "$BATCH_SIZE"
  --max_len "$MAX_LEN"
  --seed "$SEED"
  --method syner
  --llm_model "$LLM_NAME"
  --llm_alias "$LLM_ALIAS"
  --output_dir "$OUTPUT_DIR"
  --padding "$PADDING"
  --load_in_4bit
  --freeze False
  --use_lora
)

if [[ "${FAST_DEV_RUN}" == "true" ]]; then
  ARGS_COMMON+=( --fast_dev_run )
fi

# Adapte le chemin si ton script s'appelle juste "train.py"
srun python train.py "${ARGS_COMMON[@]}"

echo "✅ Terminé: $TASK | $MODEL_NAME | $LLM_ALIAS | seed-$SEED | exp=$EXP_NAME"
