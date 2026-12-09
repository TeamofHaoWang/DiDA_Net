# DiDA-Net

PyTorch implementation of *DiDA-Net: Difference and Dynamic Graph Assisted Network for RUL Prediction*.

## Introduction

DiDA-Net predicts remaining useful life (RUL) from multivariate sensor sequences. It uses differences between adjacent patches to extract degradation features and changes in predicted sensor states to update the graph of sensor relationships. The paper evaluates DiDA-Net on C-MAPSS, N-CMAPSS, and XJTU-SY.

![DiDA-Net architecture showing patch embedding, degradation modeling, and dynamic sensor correlation modeling](./images/DiDA_Net.jpg)

## Setup

1. [Install dependencies](#1-install-dependencies)
2. [Download the data](#2-download-the-data)
3. [Run the experiments](#3-run-the-experiments)

### 1. Install dependencies

From the repository root, install the dependencies. For GPU training, use a PyTorch build that matches your CUDA environment.

```bash
pip install -r requirements.txt
```

### 2. Download the data

Download the original C-MAPSS, N-CMAPSS, and XJTU-SY datasets and arrange their files as shown below. The examples use the default `data/` folder. If you already have the files, pass the folder containing the three dataset directories to `--data-root`.

```text
data/
├── CMAPSS/
│   ├── train_FD001.txt
│   ├── test_FD001.txt
│   ├── RUL_FD001.txt
│   └── ...  (FD002–FD004)
├── N_CMAPSS/
│   ├── N-CMAPSS_DS01-005.h5
│   ├── N-CMAPSS_DS03-012.h5
│   ├── N-CMAPSS_DS05.h5
│   └── N-CMAPSS_DS07.h5
└── XJTU/
    └── XJTU-SY_Bearing_Datasets/
        ├── 35Hz12kN/       (Bearing1_1–Bearing1_5)
        ├── 37.5Hz11kN/     (Bearing2_1–Bearing2_5)
        └── 40Hz10kN/       (Bearing3_1–Bearing3_5)
```

Keep each XJTU-SY bearing's CSV files in its bearing folder.

### 3. Run the experiments

```bash
python run_experiments.py --dataset CMAPSS
python run_experiments.py --dataset N_CMAPSS
python run_experiments.py --dataset XJTU
```

Use `--subsets` to select cases and `--dry-run` to preview their resolved configuration without reading data.

```bash
python run_experiments.py --dataset CMAPSS --subsets FD001 --dry-run
```

#### Main experiment settings

| Dataset | Subsets | Internal validation | Test metrics |
| --- | --- | --- | --- |
| C-MAPSS | `FD001`, `FD002`, `FD003`, `FD004` | 20% of training windows | RMSE, Score |
| N-CMAPSS | `DS01`, `DS03`, `DS05`, `DS07` | 20% of development windows | RMSE, M-Score |
| XJTU-SY | `35`, `37`, `40` | 10% of training-bearing windows | RMSE, Score\* |

DiDA-Net uses 50-step input windows, patches of length 5, and the Adam optimizer. The launcher selects the learning rate on the validation set and reports test results across five seeds per subset. Checkpoints and metrics are saved in `experiment_runs/`.

## Results

The tables below show the main comparisons reported in the paper. Values are shown as mean and standard deviation across five runs.

### C-MAPSS

![C-MAPSS comparison of DiDA-Net and baseline models by RMSE and Score on FD001–FD004](./images/CMAPSS.png)

### N-CMAPSS

![N-CMAPSS comparison of DiDA-Net and baseline models by RMSE and M-Score on DS01, DS03, DS05, and DS07](./images/NCMAPSS.png)

### XJTU-SY

![XJTU-SY comparison of DiDA-Net and baseline models by RMSE and Score star across the 35, 37.5, and 40 Hz conditions](./images/XJTU.png)
