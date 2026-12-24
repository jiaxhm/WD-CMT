# WD-CMT: Wavelet Decoupling and Complementary Mamba–Transformer Modeling for Hyperspectral Image Classification

**Wenkang Liao, Xiaohong Jia, Tong Tong, Guanghui Yan, and Yao Zhao**

Official PyTorch implementation of WD-CMT for hyperspectral image classification.

## News

- **2026/12/21** — Our paper has been accepted by **IEEE Geoscience and Remote Sensing Letters (IEEE GRSL)**.
- The source code of WD-CMT is publicly available in this repository.

## Abstract

State space models (SSMs) capture long-range context for hyperspectral image (HSI) classification, but unified 3D front-ends can prematurely mix spectral features with spatial textures, while sequential scanning limits direct nonlocal associations. We propose wavelet decoupling followed by complementary continuous–discrete modeling. A Dual-branch Spectral-Spatial Wavelet Decoupling (DSWD) module combines latent-feature Haar decomposition and adaptive detail shrinkage with multi-basis spatial wavelets and spatial-detail Mamba processing. A Continuous-Discrete Spectral-Spatial Joint Modeling (CDS-SJM) module couples continuous Mamba propagation with a discrete Transformer path enhanced by a Spatial Pixel-wise Dense Expert Mixer (SP-DEM). Fine-grained Hilbert-Schmidt Independence Criterion (HSIC) regularization is jointly optimized with classification loss to discourage redundant channel-response dependencies during training. Mean overall accuracies reach 92.66%, 98.72%, and 99.43% on HanChuan, LongKou, and Houston2013, respectively. Comparisons and ablations support the complementary roles of wavelet feature refinement, global modeling, and redundancy reduction.

**Index Terms:** Spectral-spatial wavelet decoupling, continuous-discrete joint modeling, expert feature routing, complementary representation learning.

## Overview

WD-CMT combines wavelet feature refinement with complementary Mamba and Transformer modeling for hyperspectral image classification. Its main components are:

- **DSWD (Dual-branch Spectral-Spatial Wavelet Decoupling):** combines adaptive latent-feature Haar detail refinement with multi-basis spatial wavelets and spatial-detail Mamba processing.
- **CDS-SJM (Continuous-Discrete Spectral-Spatial Joint Modeling):** integrates continuous state propagation through Mamba with direct global interactions through a Transformer branch.
- **SP-DEM (Spatial Pixel-wise Dense Expert Mixer):** adaptively transforms pixel-level features in the Transformer path.
- **HSIC (Hilbert-Schmidt Independence Criterion) regularization:** discourages redundant inter-branch channel-response dependencies during training without additional inference computation.

## Network Architecture

<p align="center">
  <img src="assets/architecture.png" alt="WD-CMT network architecture" width="100%">
</p>

**Fig. 1.** Overview of the proposed WD-CMT network. DSWD refines latent-feature and spatial-wavelet responses; CDS-SJM combines continuous state propagation with an SP-DEM-enhanced Transformer branch. HSIC regularizes inter-branch channel-relation redundancy during training only.

## Getting Started

### Environment Installation

The computational-cost experiments reported in the paper were conducted using the following environment:

| Component | Configuration |
| --- | --- |
| GPU | NVIDIA RTX 3050 Laptop GPU |
| PyTorch | 2.1.2 |
| CUDA | 11.8 |

Clone the repository:

```bash
git clone https://github.com/jiaxhm/WD-CMT.git
cd WD-CMT
```

In a compatible Python environment, install the CUDA 11.8 build of PyTorch and torchvision:

```bash
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
```

Install the other principal Python dependencies:

```bash
pip install "numpy<2" scipy scikit-learn pandas timm einops pytorch-wavelets
```

For optional FLOPs profiling, install:

```bash
pip install thop
```

The default training configuration additionally requires a compatible `selective_scan_cuda` extension. Install a version compatible with the local PyTorch and CUDA environment before running the default configuration. When the CUDA extension is unavailable, explicitly select the PyTorch selective-scan backend in the model configuration.

See the [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/) for alternative platforms. The commands above are a starting point rather than a fully version-locked environment.

### Project Structure

```text
WD-CMT/
├── main.py                       # Training and evaluation
├── models/
│   ├── wd_cmt.py                 # Proposed WD-CMT network
│   ├── vssm.py                   # VSSM implementation
│   ├── csms6s.py                 # Selective-scan operators
│   ├── csm_triton.py             # Triton scan operators
│   ├── selective_scan_torch.py   # PyTorch selective-scan implementation
│   └── __init__.py
├── utils/
│   ├── utils.py                  # Logging and utility functions
│   └── __init__.py
├── assets/
│   ├── architecture.png          # Network architecture (Fig. 1)
│   └── Fig2.png                  # Classification maps (Fig. 2)
└── README.md
```

### Dataset Preparation

The paper evaluates WD-CMT on three publicly available hyperspectral image classification benchmarks. Datasets are not bundled with this repository.

| Dataset | Spectral bands | Classes | Data source |
| --- | ---: | ---: | --- |
| HanChuan | 274 | 16 | [WHU-Hi dataset](https://rsidea.whu.edu.cn/resource_WHUHi_sharing.htm) |
| LongKou | 270 | 9 | [WHU-Hi dataset](https://rsidea.whu.edu.cn/resource_WHUHi_sharing.htm) |
| Houston2013 | 144 | 15 | [2013 IEEE GRSS Data Fusion Contest](https://www.grss-ieee.org/community/technical-committees/2013-ieee-grss-data-fusion-contest/) |

For HanChuan and LongKou, use the MATLAB-format data provided by the WHU-Hi dataset authors. For Houston2013, follow the access instructions on the official contest page and prepare the corresponding hyperspectral image and ground-truth files in MATLAB format. Observe the original dataset usage and citation requirements.

Organize the files under the project root as follows. The file names and MATLAB variable names must match the data-loading code in `main.py`.

```text
data/
├── hanchuan/
│   ├── WHU_Hi_HanChuan.mat
│   └── WHU_Hi_HanChuan_gt.mat
├── longkou/
│   ├── WHU_Hi_LongKou.mat
│   └── WHU_Hi_LongKou_gt.mat
└── Houston2013/
    ├── Houston.mat
    └── Houston_gt.mat
```

## Training and Evaluation

### Experimental Settings

The following settings are reported in the accepted paper:

| Parameter | Value |
| --- | --- |
| Optimizer | Adam |
| Training epochs | 100 |
| Initial learning rate | 0.001 |
| Minimum learning rate | 0.00001 |
| Learning-rate schedule | Cosine decay |
| Weight decay | 0.0005 |
| Training batch size | 64 |
| Validation interval | 10 epochs |
| PCA components | 30 (whitened PCA) |
| Patch size | 11 × 11 |
| Number of experts | 4 |
| HSIC loss weight | 0.8 |

The training set contains 50 labeled samples per class for HanChuan and LongKou, and 10% of the labeled samples per class for Houston2013. The remaining labels are split into validation and test sets at a ratio of 1:9. The paper reports results across five runs.

### Training

Edit `DefaultConfigs` in `main.py` to select the dataset and configure the experiment. For example:

```python
data = 'longkou'
train_epoch = 100
BATCH_SIZE_TRAIN = 64
init_lr = 0.001
patch_size = 11
pca_components = 30
seed = 345
```

The dataset identifiers for the experiments reported in the paper are:

```text
hanchuan
longkou
Houston2013
```

Run training from the project root:

```bash
python main.py
```

For the five-run evaluation protocol in the paper, repeat the experiment with different random seeds using the same training, validation and testing proportions.

### Evaluation

The training script selects model weights according to validation accuracy and evaluates the selected model on the test set. Training and evaluation are integrated into `main.py`.

Model checkpoints and evaluation logs are saved under:

```text
checkpoint_merged/<dataset>/
```

The evaluation report includes:

- Overall Accuracy (OA)
- Average Accuracy (AA)
- Kappa coefficient
- Per-class accuracy
- Training and inference time
- Number of parameters and FLOPs, when profiling is available

## Model Weights

Pretrained model checkpoints are not currently provided. Users can train WD-CMT using the instructions above.

## Experimental Results

### Quantitative Results

Classification performance of WD-CMT on the three benchmark datasets, reported as the mean ± standard deviation over five runs:

| Dataset | OA (%) | AA (%) | Kappa × 100 |
| --- | ---: | ---: | ---: |
| HanChuan | 92.66 ± 0.13 | 91.07 ± 0.18 | 91.43 ± 0.16 |
| LongKou | 98.72 ± 0.14 | 98.15 ± 0.19 | 98.32 ± 0.16 |
| Houston2013 | 99.43 ± 0.09 | 99.41 ± 0.12 | 99.39 ± 0.11 |

### Computational Cost

The following results were measured on LongKou using the same experimental settings reported in the paper:

| Parameters (M) | FLOPs per sample (M) | Inference time per sample (ms) |
| ---: | ---: | ---: |
| 0.70 | 78.39 | 0.45 ± 0.01 |

Inference time is the amortized per-sample forward time measured on an NVIDIA RTX 3050 Laptop GPU using FP32 precision with TF32 disabled.

### Classification Maps

<p align="center">
  <img src="assets/Fig2.png" alt="Classification maps on LongKou, HanChuan, and Houston2013" width="100%">
</p>

**Fig. 2.** Classification maps for LongKou (top), HanChuan (middle), and Houston2013 (bottom). The results cover labeled regions only.

## Acknowledgments

We thank the authors of [3DSS-Mamba](https://github.com/IIP-Team/3DSS-Mamba) for making their implementation publicly available.

This work was supported in part by the National Natural Science Foundation of China under Grants 62366029 and 62466032, and by the Young Scholars Science Foundation of Lanzhou Jiaotong University under Grant 2023006.

## Citation

If you find this work helpful in your research, please cite our paper.

The following citation is provisional because the paper has been accepted but its DOI and final publication details are not yet available.

```bibtex
@article{liao2026wdcmt,
  author  = {Liao, Wenkang and Jia, Xiaohong and Tong, Tong and Yan, Guanghui and Zhao, Yao},
  title   = {Wavelet Decoupling and Complementary {Mamba}--{Transformer} Modeling for Hyperspectral Image Classification},
  journal = {IEEE Geoscience and Remote Sensing Letters},
  year    = {2026},
  note    = {Accepted December 21, 2026}
}
```

## Contact

For questions regarding the implementation, please open an issue in this repository.
