# AeroChem: Physics-Informed Air Quality Forecasting

Official implementation of **"AeroChem:Closed-loop Physics-Informed State Space Modeling for Long-term Chemically-Reactive Air Quality Forecasting"**.

## Overview

AeroChem couples a Universal Differential Equation (UDE) process model with a Neural Kalman Filter for long-range forecasting. The UDE encodes physical priors — graph Laplacian diffusion, wind-driven advection, and gated chemistry reactions — as the drift term of a latent SDE, while S-Mamba serves as the data-driven measurement model. Kalman filtering fuses both sources at each step, yielding calibrated uncertainty estimates alongside point predictions.

## Repository Structure

```
AeroChem/
├── baselines/
│   ├── AeroChem_SSM/              # UDE-Kalman-Net (proposed model)
│   │   ├── arch/
│   │   │   ├── ude_kalman.py      # Main model: UDEKalmanForecaster
│   │   │   ├── physics.py         # UDEFunc, GraphLaplacian, AnisoAdvection, GatedChemReaction
│   │   │   ├── kalman.py          # NeuralKalmanCell
│   │   │   ├── measurement.py     # MambaBranch (S-Mamba encoder)
│   │   │   ├── preprocessing.py   # RobustInputScaler
│   │   │   └── losses.py          # Gaussian NLL, combined loss
│   │   └── UDEKalman_BTHSA.py     # Training configuration (KnowAirV2-BTHSA)
│   └── S_Mamba/                   # S-Mamba backbone
│       └── arch/s_mamba_arch.py
├── basicts/                       # BasicTS framework (runner, scaler, metrics)
├── datasets/
├── experiments/
│   ├── train.py                   # Training entry point
│   └── evaluate.py                # Evaluation entry point
├── conda_BasicTS2_environment.yml # Full conda environment
└── requirements.txt               # Pip dependencies
```

## Environment Setup

```bash
conda env create -f conda_BasicTS2_environment.yml
conda activate BasicTS2
```

The environment requires PyTorch 2.6 with CUDA 12 and `mamba-ssm` compiled against it. If recompiling from source:

```bash
pip install mamba-ssm --no-build-isolation
```

## Data

**KnowAirV2** — Multi-region air quality dataset combining ERA5 reanalysis meteorology, CAMS emission inventories, and ground station observations.

| Split | Region | Stations | Period | Steps |
|-------|--------|----------|--------|-------|
| KnowAirV2 | China | — | 2016–2023 | — |
| ShenzhenAir | Shenzhen | — | — | — |
| BeijingAir | Beijing | — | — | — |


**ERA5 raw data**: [https://cds.climate.copernicus.eu](https://cds.climate.copernicus.eu)

**CAMS emission inventories**: [https://atmosphere.copernicus.eu/data](https://atmosphere.copernicus.eu/data)

**Ground station observations** (China National Environmental Monitoring Centre): [https://air.cnemc.cn](https://air.cnemc.cn)

## Training

```bash
cd AeroChem
python experiments/train.py -c baselines/AeroChem_SSM/UDEKalman.py -g 0
```
Checkpoints and training logs are saved to:
```
checkpoints/UDEKalmanForecaster/KnowAirV2-BTHSA_216_216/<config_hash>/
```

**Key hyperparameters** (see `UDEKalman.py`):

| Parameter | Value |
|-----------|-------|
| Input / output length | 216 h |
| Latent state dim | 8 |
| S-Mamba d_model / layers | 96 / 3 |
| Batch size | 16 |
| Optimizer | AdamW, lr=7e-5 |
| LR schedule | CosineAnnealingWarmRestarts |
| λ_nll | 0.01 |
| λ_phy | 1e-3 |


## License

This repository is released for research purposes only.
