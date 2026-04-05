#!/bin/bash
#
# SQN Training Script for S3DIS
#
# Usage:
#   ./scripts-sqn/train.sh                                    # Default: 0.1% labels, Area 5
#   ./scripts-sqn/train.sh --labeled_point 0.01%              # 0.01% labels
#   ./scripts-sqn/train.sh --labeled_point 1 --test_area 3    # 1 pt/class, Area 3
#   ./scripts-sqn/train.sh --max_epoch 50 --gpu 1             # Custom epoch/gpu
#   ./scripts-sqn/train.sh --checkpoint path.tar              # Resume from checkpoint
#

set -e

# Project root
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Default parameters
GPU_ID=0
TEST_AREA=5
MAX_EPOCH=100
LOG_DIR="train_output"
LABELED_POINT="0.1%"
CHECKPOINT_PATH=""
CONDA_ENV="sqn-pytorch"
EARLY_STOPPING_PATIENCE=40
EARLY_STOPPING_DELTA=0.001
USE_WANDB=false
VISUALIZE_PC=false

# Parse arguments
while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu)            GPU_ID="$2"; shift 2 ;;
        --test_area)      TEST_AREA="$2"; shift 2 ;;
        --max_epoch)      MAX_EPOCH="$2"; shift 2 ;;
        --log_dir)        LOG_DIR="$2"; shift 2 ;;
        --labeled_point)  LABELED_POINT="$2"; shift 2 ;;
        --checkpoint)     CHECKPOINT_PATH="$2"; shift 2 ;;
        --conda_env)      CONDA_ENV="$2"; shift 2 ;;
        --early_stopping_patience) EARLY_STOPPING_PATIENCE="$2"; shift 2 ;;
        --early_stopping_delta)    EARLY_STOPPING_DELTA="$2"; shift 2 ;;
        --use_wandb)      USE_WANDB=true; shift ;;
        --visualize_pc)   VISUALIZE_PC=true; shift ;;
        --help|-h)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --gpu ID              GPU device ID (default: 0, -1 for CPU)"
            echo "  --test_area ID        Test area, 1-6 (default: 5)"
            echo "  --max_epoch N         Max epochs (default: 100)"
            echo "  --log_dir DIR         Output directory (default: train_output)"
            echo "  --labeled_point VAL   Annotation ratio: 0.01%/0.1%/1%/10%/100% or per-class count (default: 0.1%)"
            echo "  --checkpoint PATH     Resume from checkpoint"
            echo "  --conda_env NAME      Conda environment (default: sqn-pytorch)"
            echo "  --early_stopping_patience N  Epochs to wait before stopping (default: 40)"
            echo "  --early_stopping_delta VAL   Min improvement threshold (default: 0.001)"
            echo "  --use_wandb           Enable wandb logging"
            echo "  --visualize_pc        Visualize point cloud predictions after training"
            echo ""
            echo "Examples:"
            echo "  $0                                          # 0.1% labels, Area 5, 100 epochs"
            echo "  $0 --labeled_point 0.01% --max_epoch 200    # 0.01% labels"
            echo "  $0 --labeled_point 1 --test_area 3          # 1 point per class, Area 3"
            echo "  $0 --checkpoint train_output/.../checkpoint.tar  # Resume"
            exit 0
            ;;
        *)
            echo "Error: Unknown option $1"
            exit 1
            ;;
    esac
done

# Display configuration
echo "=========================================="
echo "SQN S3DIS Training Configuration"
echo "=========================================="
echo "  Labeled Point:  ${LABELED_POINT}"
echo "  Test Area:      ${TEST_AREA}"
echo "  GPU:            ${GPU_ID}"
echo "  Max Epoch:      ${MAX_EPOCH}"
echo "  Log Dir:        ${LOG_DIR}"
echo "  Conda Env:      ${CONDA_ENV}"
echo "  Early Stop:     patience=${EARLY_STOPPING_PATIENCE}, delta=${EARLY_STOPPING_DELTA}"
echo "  Wandb:          ${USE_WANDB}"
echo "  Visualize PC:   ${VISUALIZE_PC}"
if [ -n "${CHECKPOINT_PATH}" ]; then
    echo "  Checkpoint:     ${CHECKPOINT_PATH} (resume)"
fi
echo "=========================================="
echo ""

# Build command
CMD="conda run -n ${CONDA_ENV} python ${PROJECT_ROOT}/main_SQN_S3DIS.py"
CMD="${CMD} --test_area ${TEST_AREA}"
CMD="${CMD} --gpu ${GPU_ID}"
CMD="${CMD} --max_epoch ${MAX_EPOCH}"
CMD="${CMD} --log_dir ${LOG_DIR}"
CMD="${CMD} --labeled_point ${LABELED_POINT}"
CMD="${CMD} --early_stopping_patience ${EARLY_STOPPING_PATIENCE}"
CMD="${CMD} --early_stopping_delta ${EARLY_STOPPING_DELTA}"

if [ "${USE_WANDB}" = true ]; then
    CMD="${CMD} --use_wandb"
fi

if [ "${VISUALIZE_PC}" = true ]; then
    CMD="${CMD} --visualize_pc"
fi

if [ -n "${CHECKPOINT_PATH}" ]; then
    CMD="${CMD} --checkpoint_path ${CHECKPOINT_PATH}"
fi

# Run training
cd "${PROJECT_ROOT}"
echo "Starting SQN training..."
echo "${CMD}"
echo ""

eval ${CMD}
