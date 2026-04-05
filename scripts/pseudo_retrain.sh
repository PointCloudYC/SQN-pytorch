#!/bin/bash
#
# SQN Pseudo-Label Pipeline Script for S3DIS
#
# Full pipeline: generate pseudo-labels -> retrain from scratch -> evaluate with voting
#
# Usage:
#   ./scripts-sqn/pseudo_retrain.sh --checkpoint train_output/.../checkpoint.tar
#   ./scripts-sqn/pseudo_retrain.sh --checkpoint train_output/.../checkpoint.tar --labeled_point 0.01%
# # ./scripts-sqn/pseudo_retrain.sh --checkpoint train_output/2026-02-15_22-49-11 sqn 001pct v3/checkpoint.tar --labeled_point 0.01% --gpu 1
# ./scripts-sqn/pseudo_retrain.sh --checkpoint train_output/2026-02-13_23-30-42 SQN 01pct v2/checkpoint.tar --labeled_point 0.01% --GPU 1

# Matching official TF SQN pseudo-label retrain pipeline:
# 1. gen_pseudo: Run inference on training sub-clouds, confidence filter, save PLY
# 2. retrain: Load pseudo-labels, merge with sparse labels, train from scratch
# 3. test: Vote-based evaluation on validation set

set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Default parameters
GPU_ID=0
TEST_AREA=5
MAX_EPOCH=100
LABELED_POINT="0.01%"
CHECKPOINT_PATH=""
PSEUDO_DIR="pseudo_labels_${LABELED_POINT}"
CONDA_ENV="sqn-pytorch"
EARLY_STOPPING_PATIENCE=100
SKIP_GEN=false
SKIP_RETRAIN=false
PL_STRATEGY=""

# Parse arguments
while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu)            GPU_ID="$2"; shift 2 ;;
        --test_area)      TEST_AREA="$2"; shift 2 ;;
        --max_epoch)      MAX_EPOCH="$2"; shift 2 ;;
        --labeled_point)  LABELED_POINT="$2"; shift 2 ;;
        --checkpoint)     CHECKPOINT_PATH="$2"; shift 2 ;;
        --pseudo_dir)     PSEUDO_DIR="$2"; shift 2 ;;
        --conda_env)      CONDA_ENV="$2"; shift 2 ;;
        --patience)       EARLY_STOPPING_PATIENCE="$2"; shift 2 ;;
        --skip_gen)       SKIP_GEN=true; shift ;;
        --skip_retrain)   SKIP_RETRAIN=true; shift ;;
        --pl_strategy)    PL_STRATEGY="$2"; shift 2 ;;
        --help|-h)
            echo "Usage: $0 --checkpoint PATH [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --checkpoint PATH     Source checkpoint from initial SQN training [REQUIRED]"
            echo "  --gpu ID              GPU device ID (default: 0)"
            echo "  --test_area ID        Test area, 1-6 (default: 5)"
            echo "  --max_epoch N         Max epochs for retrain (default: 100)"
            echo "  --labeled_point VAL   Original annotation ratio (default: 0.1%)"
            echo "  --pseudo_dir DIR      Pseudo-label output directory (default: pseudo_labels)"
            echo "  --patience N          Early stopping patience for retrain (default: 100)"
            echo "  --skip_gen            Skip pseudo-label generation (use existing)"
            echo "  --skip_retrain        Skip retraining (only generate + test)"
            echo "  --pl_strategy VAL     PL filtering strategy: baseline (default) or stratified"
            exit 0
            ;;
        *)
            echo "Error: Unknown option $1"
            exit 1
            ;;
    esac
done

if [ -z "${CHECKPOINT_PATH}" ]; then
    echo "Error: --checkpoint is required"
    exit 1
fi

cd "${PROJECT_ROOT}"
PYTHON="conda run -n ${CONDA_ENV} python"

echo "=========================================="
echo "SQN Pseudo-Label Retrain Pipeline"
echo "=========================================="
echo "  Source checkpoint: ${CHECKPOINT_PATH}"
echo "  Labeled point:    ${LABELED_POINT}"
echo "  Test area:        ${TEST_AREA}"
echo "  GPU:              ${GPU_ID}"
echo "  Pseudo dir:       ${PSEUDO_DIR}"
echo "  Max epoch:        ${MAX_EPOCH}"
echo "  Patience:         ${EARLY_STOPPING_PATIENCE}"
echo "=========================================="
echo ""

# Step 1: Generate pseudo-labels
if [ "${SKIP_GEN}" = false ]; then
    echo ">>> Step 1/3: Generating pseudo-labels..."
    echo ""
    PL_STRATEGY_ARG=""
    if [ -n "${PL_STRATEGY}" ]; then
        PL_STRATEGY_ARG="--pl_strategy ${PL_STRATEGY}"
    fi
    ${PYTHON} test_SQN_S3DIS.py \
        --checkpoint_path "${CHECKPOINT_PATH}" \
        --test_area ${TEST_AREA} \
        --labeled_point "${LABELED_POINT}" \
        --gpu ${GPU_ID} \
        --gen_pseudo \
        --pseudo_dir "${PSEUDO_DIR}" \
        ${PL_STRATEGY_ARG}
    echo ""
    echo ">>> Pseudo-labels saved to ${PSEUDO_DIR}/"
    echo ""
else
    echo ">>> Step 1/3: SKIPPED (using existing pseudo-labels in ${PSEUDO_DIR}/)"
    echo ""
fi

# Step 2: Retrain from scratch with pseudo-labels
if [ "${SKIP_RETRAIN}" = false ]; then
    echo ">>> Step 2/3: Retraining with pseudo-labels..."
    echo ""
    ${PYTHON} main_SQN_S3DIS.py \
        --test_area ${TEST_AREA} \
        --gpu ${GPU_ID} \
        --max_epoch ${MAX_EPOCH} \
        --labeled_point "${LABELED_POINT}" \
        --retrain \
        --pseudo_dir "${PSEUDO_DIR}" \
        --early_stopping_patience ${EARLY_STOPPING_PATIENCE}
    echo ""
    echo ">>> Retrain complete."
    echo ""
else
    echo ">>> Step 2/3: SKIPPED"
    echo ""
fi

# Step 3: Find latest retrain checkpoint and evaluate with voting
echo ">>> Step 3/3: Evaluating with voting..."
LATEST_DIR=$(ls -td train_output/20*/ 2>/dev/null | head -1)
if [ -n "${LATEST_DIR}" ] && [ -f "${LATEST_DIR}/checkpoint.tar" ]; then
    RETRAIN_CKPT="${LATEST_DIR}/checkpoint.tar"
    echo "Using checkpoint: ${RETRAIN_CKPT}"
    ${PYTHON} test_SQN_S3DIS.py \
        --checkpoint_path "${RETRAIN_CKPT}" \
        --test_area ${TEST_AREA} \
        --labeled_point "${LABELED_POINT}" \
        --gpu ${GPU_ID}
else
    echo "WARNING: No retrain checkpoint found. Skipping evaluation."
    echo "Manually run: python test_SQN_S3DIS.py --checkpoint_path <retrain_checkpoint> --test_area ${TEST_AREA}"
fi

echo ""
echo ">>> Pipeline complete!"
