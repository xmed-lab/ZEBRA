#!/bin/bash
set -eo pipefail

usage() {
  cat <<'USAGE'
Usage: bash run.sh GPU EXP STAGES SUBJECT CKPT
  GPU      Comma-separated CUDA indices, e.g. 0 or 0,1
  EXP      Experiment name, e.g. zebra
  STAGES   Stages to run in order, using digits 1-7, e.g. 1234567
  SUBJECT  Held-out subject: 1, 2, 5 or 7
  CKPT     Stage2 checkpoint selector: last or prior

Environment: DATA_DIR, OUTPUT_TAG, RESUME_FROM_CKPT, TRAIN_ENTRY,
             EXP, STAGE, SUBJ, CKPT, MASTER_PORT, RECON_PRECISION (bf16),
             STAGE1_CKPT=brain_model, ALLOW_DATA_RELOCATION=0 (Stage2 only).
Run from any directory; relative data/checkpoint paths refer to this repository.
USAGE
}
fail() { echo "Error: $*" >&2; exit 2; }
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  usage
  exit 0
fi
[[ $# -eq 5 ]] || { usage >&2; exit 2; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

[[ "$1" =~ ^[0-9]+(,[0-9]+)*$ ]] || fail "GPU must be a comma-separated list of CUDA indices."
export MASTER_PORT=${MASTER_PORT:-$((RANDOM % 64512 + 1024))}
export CUDA_VISIBLE_DEVICES="$1"
IFS=',' read -r -a gpu_indices <<< "$CUDA_VISIBLE_DEVICES"
num_gpus=${#gpu_indices[@]}
export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"

EXP_ROOT_DIR="EXP"
TRAIN_ENTRY=${TRAIN_ENTRY:-"zebra"}
exp=${EXP:-$2}
stage=${STAGE:-$3}
subj=${SUBJ:-$4}
ckpt=${CKPT:-$5}
OUTPUT_TAG=${OUTPUT_TAG:-$ckpt}
DATA_DIR=${DATA_DIR:-"./NSD_fsLR"}
RECON_PRECISION=${RECON_PRECISION:-"bf16"}
RESUME_FROM_CKPT=${RESUME_FROM_CKPT:-""}
STAGE1_CKPT=${STAGE1_CKPT:-"brain_model"}
ALLOW_DATA_RELOCATION=${ALLOW_DATA_RELOCATION:-0}

[[ "$TRAIN_ENTRY" =~ ^[A-Za-z0-9_]+$ ]] || fail "Invalid TRAIN_ENTRY."
[[ -f "train_${TRAIN_ENTRY}.py" ]] || fail "Missing train_${TRAIN_ENTRY}.py in $SCRIPT_DIR."
[[ "$exp" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || fail "EXP must be a simple directory name."
[[ "$OUTPUT_TAG" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || fail "OUTPUT_TAG must be a simple directory name."
[[ "$stage" =~ ^[1-7]+$ ]] || fail "STAGES must contain only digits 1-7."
[[ "$subj" =~ ^(1|2|5|7)$ ]] || fail "SUBJECT must be 1, 2, 5 or 7."
[[ "$ckpt" == "last" || "$ckpt" == "prior" ]] || fail "CKPT must be last or prior."
[[ "$RECON_PRECISION" == "bf16" ]] || fail "This release uses BF16 reconstruction."
[[ "$STAGE1_CKPT" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || fail "STAGE1_CKPT must be a checkpoint filename stem."
[[ "$ALLOW_DATA_RELOCATION" == 0 || "$ALLOW_DATA_RELOCATION" == 1 ]] || fail "ALLOW_DATA_RELOCATION must be 0 or 1."
[[ "$MASTER_PORT" =~ ^[0-9]+$ ]] && (( 10#$MASTER_PORT >= 1 && 10#$MASTER_PORT <= 65535 )) || fail "MASTER_PORT must be between 1 and 65535."
if [[ -n "$RESUME_FROM_CKPT" && "$stage" == *1* && "$stage" == *2* ]]; then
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

launch_args=(launch --num_processes "$num_gpus" --main_process_port "$MASTER_PORT")
if (( num_gpus > 1 )); then
  launch_args+=(--multi_gpu)
fi

SUBJ_DIR="./${EXP_ROOT_DIR}/exp_${exp}/subj_${subj}"
mkdir -p "$SUBJ_DIR"
timestamp=$(date +"%H:%M_%Y-%m-%d")

if [[ "$stage" == *"1"* ]]; then
  accelerate "${launch_args[@]}" \
        "train_${TRAIN_ENTRY}.py" \
        --subj "$subj" \
        --batch_size 16 \
        --num_epochs 50 \
        --max_lr 1e-4 \
        --data_dir "$DATA_DIR" \
        --pretrain \
        "${resume_args[@]}" \
        --exp_dir "$SUBJ_DIR" \
        | tee "$SUBJ_DIR/backbone_log_$timestamp.txt"
fi

if [[ "$stage" == *"2"* ]]; then
  accelerate "${launch_args[@]}" \
        "train_${TRAIN_ENTRY}.py" \
        --subj "$subj" \
        --batch_size 16 \
        --num_epochs 50 \
        --max_lr 1e-4 \
        --data_dir "$DATA_DIR" \
        "${stage2_args[@]}" \
        "${resume_args[@]}" \
        --exp_dir "$SUBJ_DIR" \
        | tee "$SUBJ_DIR/prior_log_$timestamp.txt"
fi

if [[ "$stage" == *"3"* ]]; then
  python -u eval/recon.py --subj "$subj" --ckpt "$ckpt" --exp "$exp" --root_dir "$EXP_ROOT_DIR" \
        --data_dir "$DATA_DIR" --precision "$RECON_PRECISION" --output_tag "$OUTPUT_TAG" \
        | tee "$SUBJ_DIR/recon_log_$timestamp.txt"
fi

if [[ "$stage" == *"4"* ]]; then
  python -u eval/run_metrics.py --exp "$exp" --subj "$subj" --ckpt "$OUTPUT_TAG" --root_dir "$EXP_ROOT_DIR" \
        | tee "$SUBJ_DIR/eval_res--$OUTPUT_TAG.txt"
fi

if [[ "$stage" == *"5"* ]]; then
  python -u eval/caption_keyframe.py --subj "$subj" --ckpt "$OUTPUT_TAG" --exp "$exp" --root_dir "$EXP_ROOT_DIR" \
        | tee "$SUBJ_DIR/cap_log_$timestamp.txt"
fi

if [[ "$stage" == *"6"* ]]; then
  python -u eval/recon_enhance.py --subj "$subj" --exp "$exp" --ckpt "$OUTPUT_TAG" --root_dir "$EXP_ROOT_DIR" \
        | tee "$SUBJ_DIR/recon_enhance_log_$timestamp.txt"
fi

if [[ "$stage" == *"7"* ]]; then
  python -u eval/run_metrics.py --mode enhance --exp "$exp" --subj "$subj" --ckpt "$OUTPUT_TAG" \
        --root_dir "$EXP_ROOT_DIR" | tee "$SUBJ_DIR/eval_res_enhance--$OUTPUT_TAG.txt"
fi
