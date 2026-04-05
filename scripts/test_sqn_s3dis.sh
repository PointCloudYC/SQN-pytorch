#!/bin/bash
#
# SQN Testing/Inference Script for S3DIS
#
# Vote-based evaluation with confusion matrix and per-class IoU breakdown.
#
# Usage:
#   ./scripts-sqn/test.sh --checkpoint train_output/.../checkpoint.tar
#   ./scripts-sqn/test.sh --checkpoint path.tar --labeled_point 0.01% --test_area 3
#

set -e

# Project root
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Default parameters
GPU_ID=0
TEST_AREA=5
LOG_DIR="test_output"
LABELED_POINT="0.1%"
CHECKPOINT_PATH=""
CONDA_ENV="sqn-pytorch"

# Parse arguments
while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu)            GPU_ID="$2"; shift 2 ;;
        --test_area)      TEST_AREA="$2"; shift 2 ;;
        --log_dir)        LOG_DIR="$2"; shift 2 ;;
        --labeled_point)  LABELED_POINT="$2"; shift 2 ;;
        --checkpoint)     CHECKPOINT_PATH="$2"; shift 2 ;;
        --conda_env)      CONDA_ENV="$2"; shift 2 ;;
        --help|-h)
            echo "Usage: $0 --checkpoint PATH [OPTIONS]"
            echo ""
            echo "Required:"
            echo "  --checkpoint PATH     Path to model checkpoint (.tar)"
            echo ""
            echo "Options:"
            echo "  --test_area ID        Test area, 1-6 (default: 5)"
            echo "  --gpu ID              GPU device ID (default: 0, -1 for CPU)"
            echo "  --log_dir DIR         Output directory (default: test_output)"
            echo "  --labeled_point VAL   Annotation ratio used in training (default: 0.1%)"
            echo "  --conda_env NAME      Conda environment (default: sqn-pytorch)"
            echo ""
            echo "Examples:"
            echo "  $0 --checkpoint train_output/2025-01-01/checkpoint.tar"
            echo "  $0 --checkpoint path.tar --labeled_point 0.01% --test_area 3"
            exit 0
            ;;
        *)
            echo "Error: Unknown option $1"
            exit 1
            ;;
    esac
done

# Validate checkpoint
if [ -z "${CHECKPOINT_PATH}" ]; then
    echo "Error: --checkpoint is required"
    echo "Usage: $0 --checkpoint PATH [OPTIONS]"
    exit 1
fi

if [ ! -f "${CHECKPOINT_PATH}" ]; then
    echo "Error: Checkpoint not found: ${CHECKPOINT_PATH}"
    exit 1
fi

# Display configuration
echo "=========================================="
echo "SQN S3DIS Testing Configuration"
echo "=========================================="
echo "  Checkpoint:    ${CHECKPOINT_PATH}"
echo "  Labeled Point: ${LABELED_POINT}"
echo "  Test Area:     ${TEST_AREA}"
echo "  GPU:           ${GPU_ID}"
echo "  Output:        ${LOG_DIR}"
echo "  Conda Env:     ${CONDA_ENV}"
echo "=========================================="
echo ""

# Build command
CMD="conda run -n ${CONDA_ENV} python ${PROJECT_ROOT}/test_SQN_S3DIS.py"
CMD="${CMD} --checkpoint_path ${CHECKPOINT_PATH}"
CMD="${CMD} --test_area ${TEST_AREA}"
CMD="${CMD} --gpu ${GPU_ID}"
CMD="${CMD} --log_dir ${LOG_DIR}"
CMD="${CMD} --labeled_point ${LABELED_POINT}"

# Run testing
cd "${PROJECT_ROOT}"
echo "Starting SQN testing..."
echo "${CMD}"
echo ""

eval ${CMD}
