# SQN-pytorch

[![Python 3.7](https://img.shields.io/badge/Python-3.7-blue.svg)](https://www.python.org/downloads/release/python-370/)
[![PyTorch 1.12](https://img.shields.io/badge/PyTorch-1.12+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**PyTorch implementation of [SQN (Semantic Query Network)](https://arxiv.org/abs/2104.04891) for weakly-supervised 3D point cloud semantic segmentation.**

This repository provides a modern PyTorch implementation of SQN, enabling weakly-supervised 3D semantic segmentation with as little as **0.1% labeled points**. Built on top of RandLA-Net, SQN replaces the decoder with a Semantic Query Module that efficiently propagates sparse annotations to dense predictions.

## Key Features

- Modern PyTorch implementation (CUDA 11.x/12.x compatible)
- First PyTorch reproduction of SQN (original is TensorFlow 1.x)
- Class-stratified pseudo-labeling for improved performance
- Vote-based evaluation matching official protocol
- Pre-trained checkpoints available

## Results

### S3DIS Area 5 (0.1% Labels)

| Method | Labels | mIoU (%) | Notes |
|--------|:------:|:--------:|-------|
| RandLA-Net (Baseline) | 100% | 62.59 | Full supervision |
| SQN (Ours) | 0.1% | 57.52 | Weakly-supervised |
| **SQN + Pseudo-Label (Ours)** | 0.1% | **60.55** | +3.03% improvement |
| SQN (Paper, TensorFlow) | 0.1% | 61.4 | Gap: -0.85% |

### Comparison with SOTA (S3DIS Area 5, 0.1% Labels)

| Method | mIoU (%) | Year |
|--------|:--------:|:----:|
| SQN (Ours, PyTorch) | 57.52 | - |
| SQN + Pseudo-Label (Ours) | **60.55** | - |
| SQN (Paper, TensorFlow) | 61.4 | ECCV 2022 |
| CPCM (MinkNet) | 66.3 | CVPR 2024 |
| PointCT (PointTrans) | 71.2 | WACV 2024 |

## Installation

### Requirements

- Python 3.7
- PyTorch 1.12.1+
- CUDA 11.x (tested with CUDA 11.3)

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/SQN-pytorch.git
cd SQN-pytorch

# Install dependencies
pip install -r requirements.txt

# Compile C++ extensions (for KNN search and grid subsampling)
bash compile_op.sh
```

## Data Preparation

### S3DIS Dataset

1. Download S3DIS from [http://buildingparser.stanford.edu/dataset.html](http://buildingparser.stanford.edu/dataset.html)

2. Extract and create a symlink:
   ```bash
   ln -s /path/to/Stanford3dDataset_v1.2_Aligned_Version data/S3DIS
   ```

3. Run data preparation:
   ```bash
   python utils/data_prepare_s3dis.py
   ```

See [data/README.md](data/README.md) for detailed instructions.

## Usage

### Training SQN (0.1% Labels)

```bash
# Basic training
python train_scripts/main_SQN_S3DIS.py --test_area 5 --gpu 0 --labeled_point 0.1% --max_epoch 100

# With wandb logging
python train_scripts/main_SQN_S3DIS.py --test_area 5 --gpu 0 --labeled_point 0.1% --use_wandb

# Different label ratios
python train_scripts/main_SQN_S3DIS.py --test_area 5 --gpu 0 --labeled_point 1%
python train_scripts/main_SQN_S3DIS.py --test_area 5 --gpu 0 --labeled_point 1  # 1 point per class
```

### Testing with Vote-Based Evaluation

```bash
# Standard testing
python test_scripts/test_SQN_S3DIS.py --checkpoint_path path/to/checkpoint.tar --test_area 5 --labeled_point 0.1%

# Generate pseudo-labels for retraining
python test_scripts/test_SQN_S3DIS.py --checkpoint_path path/to/checkpoint.tar --test_area 5 --labeled_point 0.1% --gen_pseudo --pseudo_dir pseudo_labels
```

### Pseudo-Label Retraining

```bash
# Step 1: Generate pseudo-labels
python test_scripts/test_SQN_S3DIS.py --checkpoint_path path/to/best_checkpoint.tar --test_area 5 --labeled_point 0.1% --gen_pseudo --pseudo_dir pseudo_labels --pl_strategy stratified

# Step 2: Retrain with pseudo-labels
python train_scripts/main_SQN_S3DIS.py --test_area 5 --gpu 0 --labeled_point 0.1% --retrain --pseudo_dir pseudo_labels
```

### RandLA-Net Baseline

```bash
# Train fully-supervised RandLA-Net
python train_scripts/main_S3DIS.py --test_area 5 --gpu 0 --max_epoch 100

# Test RandLA-Net
python test_scripts/test_S3DIS.py --checkpoint_path path/to/checkpoint.tar --test_area 5
```

## Pre-trained Models

Pre-trained checkpoints are available on Google Drive:

| Model | Labels | mIoU | Link |
|-------|--------|------|------|
| SQN + Pseudo-Label | 0.1% | 60.55% | [Download]() |
| SQN | 0.1% | 57.52% | [Download]() |
| RandLA-Net | 100% | 62.59% | [Download]() |

Download and place checkpoints in your working directory, then run:

```bash
python test_scripts/test_SQN_S3DIS.py --checkpoint_path sqn_s3dis_0.1pct_pseudo.tar --test_area 5 --labeled_point 0.1%
```

## Architecture

### SQN Network

```
Input (XYZRGB) → fc0 (6→8)
       ↓
Encoder (5 layers with Dilated Residual Blocks + Random Sampling)
       - Layer 1: 8→32 dims, 40960→10240 points
       - Layer 2: 32→128 dims, 10240→2560 points
       - Layer 3: 128→256 dims, 2560→640 points
       - Layer 4: 256→512 dims, 640→160 points
       - Layer 5: 512→1024 dims, 160→40 points
       ↓
Semantic Query Module (replaces decoder)
       - KNN interpolation (K=3) from each encoder scale
       - Concatenate multi-scale features: 1952 dims
       - MLP: 1952→256→128→64→64→32→13
       ↓
Output: Per-point semantic labels
```

### Key Differences from RandLA-Net

1. **No decoder**: SQN replaces the decoder with a lightweight Semantic Query Module
2. **Query-based**: Training uses sparse annotated points (M≈40) as queries
3. **Dense prediction**: Testing uses all points (N=40960) as queries
4. **Augmentation doubling**: Effective batch size doubled during training

## Project Structure

```
SQN-pytorch/
├── sqn/                          # SQN core implementation
│   ├── SQN_modules.py            # Semantic Query Module
│   └── sqn_s3dis_dataset.py      # S3DIS sparse label dataset
├── randlanet/                    # Base RandLA-Net implementation
│   ├── RandLANet.py              # Network architecture
│   ├── helper_tool.py            # Configurations and utilities
│   ├── helper_ply.py             # PLY I/O utilities
│   └── pytorch_utils.py          # PyTorch utilities
├── datasets/                     # Dataset loaders
│   └── s3dis_dataset.py          # S3DIS dataset
├── train_scripts/                # Training scripts
│   ├── main_SQN_S3DIS.py         # SQN training
│   └── main_S3DIS.py             # RandLA-Net training
├── test_scripts/                 # Testing scripts
│   ├── test_SQN_S3DIS.py         # SQN testing (vote-based)
│   └── test_S3DIS.py             # RandLA-Net testing
├── scripts/                      # Shell scripts
├── utils/                        # Utility scripts and C++ extensions
│   ├── data_prepare_s3dis.py     # S3DIS preprocessing
│   ├── nearest_neighbors/        # KNN search (NanoFLANN)
│   └── cpp_wrappers/             # Grid subsampling
├── requirements.txt
├── LICENSE
└── README.md
```

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{hu2022sqn,
  title={SQN: Weakly-Supervised Semantic Segmentation of Large-Scale 3D Point Clouds},
  author={Hu, Qingyong and Fang, Bo and Wang, Anquan and Liu, Shengjia and Guo, Yulan and Wang, Qingjie and Liu, Li and Chen, Chengzhong and Wang, Nenglun and Cheng, Ming-Ming},
  booktitle={Computer Vision--ECCV 2022: 17th European Conference, Tel Aviv, Israel, October 23--27, 2022, Proceedings, Part III},
  pages={640--657},
  year={2022},
  organization={Springer}
}
```

If you use the base RandLA-Net architecture:

```bibtex
@article{hu2020randla,
  title={RandLA-Net: Efficient Semantic Segmentation of Large-Scale Point Clouds},
  author={Hu, Qingyong and Yang, Bo and Xie, Linhai and Rosa, Stefano and Guo, Yulan and Wang, Zhihua and Trigoni, Niki and Markham, Andrew},
  journal={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2020}
}
```

## Acknowledgments

- [QingyongHu/SQN](https://github.com/QingyongHu/SQN) - Official TensorFlow implementation
- [QingyongHu/RandLA-Net](https://github.com/QingyongHu/RandLA-Net) - RandLA-Net base implementation
- [qiqihaer/RandLA-Net-pytorch](https://github.com/qiqihaer/RandLA-Net-pytorch) - PyTorch RandLA-Net reference

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
