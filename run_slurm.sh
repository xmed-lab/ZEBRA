#!/bin/bash
#SBATCH --job-name=zebra
#SBATCH -p normal
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --mem=64G
#SBATCH -t 24:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
set -eo pipefail

usage() {
  cat <<'USAGE'
Usage: sbatch [cluster options] run_slurm.sh
Submit from the repository root, or export ZEBRA_ROOT=/absolute/path/to/ZEBRA.
Environment: EXP=zebra STAGE=1234567 SUBJ=1 CKPT=last DATA_DIR=./NSD_fsLR
             OUTPUT_TAG, RESUME_FROM_CKPT, TRAIN_ENTRY, MASTER_PORT,
             WANDB_ROOT, SETUP_COMMAND, RECON_PRECISION (bf16),
             STAGE1_CKPT=brain_model, ALLOW_DATA_RELOCATION=0 (Stage2 only).
This launcher supports one node and preserves Slurm's CUDA_VISIBLE_DEVICES.
The cluster partition, account and resource allocation can be set with sbatch.
USAGE
}
fail() { echo "Error: $*" >&2; exit 2; }
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  usage
  exit 0
fi
[[ $# -eq 0 ]] || { usage >&2; exit 2; }

# Slurm executes a spool copy of this script, so BASH_SOURCE is not the project.
SCRIPT_DIR=${ZEBRA_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}}
[[ -d "$SCRIPT_DIR" ]] || fail "Repository directory does not exist: $SCRIPT_DIR"
cd "$SCRIPT_DIR"
SCRIPT_DIR="$PWD"
[[ -f run.sh && -f train_zebra.py ]] || fail "Set ZEBRA_ROOT to the repository root, or submit from it."

# Load your cluster's CUDA and Python environment before submission, or set
# SETUP_COMMAND to a shell command such as "source /path/to/conda.sh && conda activate zebra".
if [[ -n "${SETUP_COMMAND:-}" ]]; then
  eval "$SETUP_COMMAND"
fi

TRAIN_ENTRY=${TRAIN_ENTRY:-"zebra"}
EXP=${EXP:-"zebra"}
STAGE=${STAGE:-"1234567"}
SUBJ=${SUBJ:-1}
CKPT=${CKPT:-"last"}
DATA_DIR=${DATA_DIR:-"./NSD_fsLR"}
RECON_PRECISION=${RECON_PRECISION:-"bf16"}
RESUME_FROM_CKPT=${RESUME_FROM_CKPT:-""}
OUTPUT_TAG=${OUTPUT_TAG:-$CKPT}
STAGE1_CKPT=${STAGE1_CKPT:-"brain_model"}
ALLOW_DATA_RELOCATION=${ALLOW_DATA_RELOCATION:-0}

[[ "$TRAIN_ENTRY" =~ ^[A-Za-z0-9_]+$ ]] || fail "Invalid TRAIN_ENTRY."
[[ -f "train_${TRAIN_ENTRY}.py" ]] || fail "Missing train_${TRAIN_ENTRY}.py in $SCRIPT_DIR."
[[ "$EXP" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || fail "EXP must be a simple directory name."
[[ "$OUTPUT_TAG" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || fail "OUTPUT_TAG must be a simple directory name."
[[ "$STAGE" =~ ^[1-7]+$ ]] || fail "STAGE must contain only digits 1-7."
[[ "$SUBJ" =~ ^(1|2|5|7)$ ]] || fail "SUBJ must be 1, 2, 5 or 7."
[[ "$CKPT" == "last" || "$CKPT" == "prior" ]] || fail "CKPT must be last or prior."
[[ "$RECON_PRECISION" == "bf16" ]] || fail "This release uses BF16 reconstruction."
[[ "$STAGE1_CKPT" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || fail "STAGE1_CKPT must be a checkpoint filename stem."
[[ "$ALLOW_DATA_RELOCATION" == 0 || "$ALLOW_DATA_RELOCATION" == 1 ]] || fail "ALLOW_DATA_RELOCATION must be 0 or 1."
[[ "${SLURM_JOB_NUM_NODES:-${SLURM_NNODES:-1}}" == "1" ]] || fail "This launcher supports one node only."
if [[ -n "$RESUME_FROM_CKPT" && "$STAGE" == *1* && "$STAGE" == *2* ]]; then
  fail "Resume one training stage at a time; Stage1 and Stage2 use different checkpoints."
fi

stage2_args=(--stage1_ckpt "$STAGE1_CKPT")
if [[ "$ALLOW_DATA_RELOCATION" == 1 ]]; then
  stage2_args+=(--allow_data_relocation)
fi

resume_args=()
if [[ -n "$RESUME_FROM_CKPT" ]]; then
  resume_args=(--resume_from_ckpt "$RESUME_FROM_CKPT")
fi

num_gpus=${SLURM_GPUS_ON_NODE:-}
if [[ -z "$num_gpus" && -n "${SLURM_JOB_GPUS:-}" ]]; then
  IFS=',' read -r -a gpu_indices <<< "$SLURM_JOB_GPUS"
  num_gpus=${#gpu_indices[@]}
fi
num_gpus=${num_gpus:-1}
[[ "$num_gpus" =~ ^[1-9][0-9]*$ ]] || fail "SLURM_GPUS_ON_NODE must be a positive GPU count."
export MASTER_PORT=${MASTER_PORT:-$((RANDOM % 64512 + 1024))}
[[ "$MASTER_PORT" =~ ^[0-9]+$ ]] && (( 10#$MASTER_PORT >= 1 && 10#$MASTER_PORT <= 65535 )) || fail "MASTER_PORT must be between 1 and 65535."
export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"

launch_args=(launch --num_processes "$num_gpus" --main_process_port "$MASTER_PORT")
if (( num_gpus > 1 )); then
  launch_args+=(--multi_gpu)
fi

WANDB_ROOT=${WANDB_ROOT:-"$SCRIPT_DIR/wandb"}
mkdir -p "$WANDB_ROOT/.cache" "$WANDB_ROOT/.config"
export WANDB_DIR="$WANDB_ROOT"
export WANDB_CACHE_DIR="$WANDB_ROOT/.cache"
export WANDB_CONFIG_DIR="$WANDB_ROOT/.config"
export WANDB_ARTIFACT_DIR="$WANDB_ROOT/artifacts"

EXP_ROOT_DIR="EXP"
SUBJ_DIR="./${EXP_ROOT_DIR}/exp_${EXP}/subj_${SUBJ}"
mkdir -p "$SUBJ_DIR"
timestamp=$(date +"%H:%M_%Y-%m-%d")

echo "num_gpus=${num_gpus} EXP=${EXP} STAGE=${STAGE} SUBJ=${SUBJ} CKPT=${CKPT} DATA_DIR=${DATA_DIR}"

if [[ "$STAGE" == *"1"* ]]; then
  accelerate "${launch_args[@]}" \
        "train_${TRAIN_ENTRY}.py" --subj "$SUBJ" --batch_size 16 --num_epochs 50 --max_lr 5e-5 \
        --data_dir "$DATA_DIR" --pretrain "${resume_args[@]}" --exp_dir "$SUBJ_DIR" \
        | tee "$SUBJ_DIR/backbone_log_$timestamp.txt"
fi

if [[ "$STAGE" == *"2"* ]]; then
  accelerate "${launch_args[@]}" \
        "train_${TRAIN_ENTRY}.py" --subj "$SUBJ" --batch_size 16 --num_epochs 50 --max_lr 5e-5 \
        --data_dir "$DATA_DIR" "${stage2_args[@]}" "${resume_args[@]}" --exp_dir "$SUBJ_DIR" \
        | tee "$SUBJ_DIR/prior_log_$timestamp.txt"
fi

if [[ "$STAGE" == *"3"* ]]; then
  python -u eval/recon.py --subj "$SUBJ" --ckpt "$CKPT" --exp "$EXP" --root_dir "$EXP_ROOT_DIR" \
        --data_dir "$DATA_DIR" --precision "$RECON_PRECISION" --output_tag "$OUTPUT_TAG" \
        | tee "$SUBJ_DIR/recon_log_$timestamp.txt"
fi

if [[ "$STAGE" == *"4"* ]]; then
  python -u eval/run_metrics.py --exp "$EXP" --subj "$SUBJ" --ckpt "$OUTPUT_TAG" --root_dir "$EXP_ROOT_DIR" \
        | tee "$SUBJ_DIR/eval_res--$OUTPUT_TAG.txt"
fi

if [[ "$STAGE" == *"5"* ]]; then
  python -u eval/caption_keyframe.py --subj "$SUBJ" --ckpt "$OUTPUT_TAG" --exp "$EXP" --root_dir "$EXP_ROOT_DIR" \
        | tee "$SUBJ_DIR/cap_log_$timestamp.txt"
fi

if [[ "$STAGE" == *"6"* ]]; then
  python -u eval/recon_enhance.py --subj "$SUBJ" --exp "$EXP" --ckpt "$OUTPUT_TAG" --root_dir "$EXP_ROOT_DIR" \
        | tee "$SUBJ_DIR/recon_enhance_log_$timestamp.txt"
fi

if [[ "$STAGE" == *"7"* ]]; then
  python -u eval/run_metrics.py --mode enhance --exp "$EXP" --subj "$SUBJ" --ckpt "$OUTPUT_TAG" \
        --root_dir "$EXP_ROOT_DIR" | tee "$SUBJ_DIR/eval_res_enhance--$OUTPUT_TAG.txt"
fi
