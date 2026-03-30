"""
UDE-Kalman-Net Configuration for KnowAirV2-BTHSA Dataset
Universal Differential Equation + Neural Kalman Filter for Air Quality Forecasting
Beijing-Tianjin-Hebei and Surrounding Areas: 228 stations
"""

import os
import sys
from easydict import EasyDict
sys.path.append(os.path.abspath(__file__ + '/../../..'))

from basicts.metrics import masked_mae, masked_mse, masked_rmse, masked_smape
from basicts.data import TimeSeriesForecastingDataset
from basicts.runners import SimpleTimeSeriesForecastingRunner
from basicts.scaler import ZScoreScaler
from basicts.utils import get_regular_settings

from .arch.ude_kalman import UDEKalmanForecaster, gaussian_nll_loss, LAMBDA_NLL, LAMBDA_PHY


def combined_mae_nll_loss(prediction, target, sigma2, drift_reg=None, null_val=float('nan')):
    """L = L_MAE + λ_nll · L_NLL + λ_phy · ‖F_drift‖²_F"""
    mae = masked_mae(prediction, target, null_val=null_val)
    nll = gaussian_nll_loss(prediction, sigma2, target, null_val=null_val)
    loss = mae + LAMBDA_NLL * nll
    if drift_reg is not None:
        loss = loss + LAMBDA_PHY * drift_reg
    return loss

############################## Hot Parameters ##############################
# Dataset & Metrics configuration
DATA_NAME = 'KnowAirV2-BTHSA'  # Dataset name
regular_settings = get_regular_settings(DATA_NAME)
# INPUT_LEN = regular_settings['INPUT_LEN']  # Length of input sequence (72h)
# OUTPUT_LEN = regular_settings['OUTPUT_LEN']  # Length of output sequence (72h)
INPUT_LEN = 216
OUTPUT_LEN = 216
TRAIN_VAL_TEST_RATIO = regular_settings['TRAIN_VAL_TEST_RATIO']
NORM_EACH_CHANNEL = regular_settings['NORM_EACH_CHANNEL']
RESCALE = regular_settings['RESCALE']
NULL_VAL = regular_settings['NULL_VAL']

# Model architecture
MODEL_ARCH = UDEKalmanForecaster
NUM_NODES = 228  # BTHSA region stations

# Model parameters for UDE-Kalman-Net
MODEL_PARAM = {
    # ===== General Parameters (Required by BasicTS) =====
    "seq_len": INPUT_LEN,                      # Input sequence length (216h = 9 days)
    "pred_len": OUTPUT_LEN,                    # Prediction length (216h = 9 days)
    "num_nodes": NUM_NODES,                    # Number of monitoring stations (228)
    "input_dim": 19,                           # Total input features
    "output_dim": 1,                           # Output dimension (PM2.5 only)
    
    # ===== UDE (Universal Differential Equation) Parameters =====
    "state_dim": 8,                            # Latent state dimension
    "ude_hidden_dim": 96,                      # Hidden dimension for UDE neural network
    "physics_weight": 0.1,                     # Weight of physics term (Graph Laplacian)
    "adjacency_path": 'datasets/KnowAirV2-BTHSA/adj_mx.pkl',  # Spatial adjacency
    
    # ===== S-Mamba (Measurement Model) Parameters =====
    "backbone_type": "mamba",                  # 'mamba' or 'lstm' (ablation)
    "d_model": 96,                             # Hidden dimension for S-Mamba
    "d_state": 16,                             # SSM state expansion
    "d_ff": 192,                               # Feed-forward dimension (2x d_model)
    "e_layers": 3,                             # Number of S-Mamba encoder layers
    "embed": "timeF",                          # Time embedding type
    "freq": "h",                               # Frequency (hourly)
    "time_of_day_size": 24,                    # Hours in a day
    "use_norm": False,                         # We normalize manually in model forward to have full control
    "activation": "gelu",                      # Activation function
    
    # ===== Solver Parameters =====
    "solver_dt": 1.0,                          # Time step for SDE solver (hourly)
    "solver_method": "euler",                  # Solver method: 'euler' or 'sde'
    
    # ===== General Training Parameters =====
    "dropout": 0.2,                            # Dropout rate
}

NUM_EPOCHS = 100

############################## General Configuration ##############################
CFG = EasyDict()
CFG.DESCRIPTION = f'UDE-Kalman-Net on KnowAirV2-BTHSA - Physics + Data fusion via Kalman filtering'
CFG.GPU_NUM = 1

# Runner
CFG.RUNNER = SimpleTimeSeriesForecastingRunner

############################## Environment Configuration ##############################
CFG.ENV = EasyDict()
CFG.ENV.SEED = 42

############################## Dataset Configuration ##############################
CFG.DATASET = EasyDict()
CFG.DATASET.NAME = DATA_NAME
CFG.DATASET.TYPE = TimeSeriesForecastingDataset
CFG.DATASET.PARAM = EasyDict({
    'dataset_name': DATA_NAME,
    'train_val_test_ratio': TRAIN_VAL_TEST_RATIO,
    'input_len': INPUT_LEN,
    'output_len': OUTPUT_LEN,
})

############################## Scaler Configuration ##############################
CFG.SCALER = EasyDict()
CFG.SCALER.TYPE = ZScoreScaler
CFG.SCALER.PARAM = EasyDict({
    'dataset_name': DATA_NAME,
    'train_ratio': TRAIN_VAL_TEST_RATIO[0],
    'norm_each_channel': NORM_EACH_CHANNEL,
    'rescale': RESCALE,
})

############################## Model Configuration ##############################
CFG.MODEL = EasyDict()
CFG.MODEL.NAME = MODEL_ARCH.__name__
CFG.MODEL.ARCH = MODEL_ARCH
CFG.MODEL.PARAM = MODEL_PARAM

# Use ALL 19 features including emissions (important for chemistry modeling)
# Features 0-13: PM2.5, O3, 8 meteorological vars, 4 temporal features
# Features 14-18: Emissions (NOx, VOC, SO2, NH3, PM2.5_emission)
# Model internally normalizes covariates (channels 1-18) to prevent numerical overflow
CFG.MODEL.FORWARD_FEATURES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]
CFG.MODEL.TARGET_FEATURES = [0]  # Predict PM2.5

############################## Metrics Configuration ##############################
CFG.METRICS = EasyDict()
CFG.METRICS.FUNCS = EasyDict({
    'MAE': masked_mae,
    'MSE': masked_mse,
    'RMSE': masked_rmse,
    'SMAPE': masked_smape
})
CFG.METRICS.TARGET = 'MAE'
CFG.METRICS.NULL_VAL = NULL_VAL

############################## Training Configuration ##############################
CFG.TRAIN = EasyDict()
CFG.TRAIN.NUM_EPOCHS = NUM_EPOCHS
CFG.TRAIN.CKPT_SAVE_DIR = os.path.join(
    'checkpoints',
    MODEL_ARCH.__name__,
    '_'.join([DATA_NAME, str(INPUT_LEN), str(OUTPUT_LEN)])
)
CFG.TRAIN.LOSS = combined_mae_nll_loss

# Optimizer settings - AdamW
CFG.TRAIN.OPTIM = EasyDict()
CFG.TRAIN.OPTIM.TYPE = "AdamW"
CFG.TRAIN.OPTIM.PARAM = {
    "lr": 7e-5,                    # Learning rate
    "weight_decay": 1e-4,          # Weight decay
    "betas": (0.9, 0.999),         # Adam betas
    "eps": 1e-8                    # Epsilon
}

# Learning rate scheduler - CosineAnnealingWarmRestarts
CFG.TRAIN.LR_SCHEDULER = EasyDict()
CFG.TRAIN.LR_SCHEDULER.TYPE = "CosineAnnealingWarmRestarts"
CFG.TRAIN.LR_SCHEDULER.PARAM = {
    "T_0": 10,                     # Restart period
    "T_mult": 2,                   # Period multiplier
    "eta_min": 1e-6,              # Minimum LR
}

# Gradient clipping
CFG.TRAIN.CLIP_GRAD_PARAM = {
    'max_norm': 1.0
}

# Train data loader
CFG.TRAIN.DATA = EasyDict()
CFG.TRAIN.DATA.BATCH_SIZE = 16
CFG.TRAIN.DATA.SHUFFLE = True
CFG.TRAIN.DATA.NUM_WORKERS = 4
CFG.TRAIN.DATA.PIN_MEMORY = True

############################## Validation Configuration ##############################
CFG.VAL = EasyDict()
CFG.VAL.INTERVAL = 1
CFG.VAL.DATA = EasyDict()
CFG.VAL.DATA.BATCH_SIZE = 32
CFG.VAL.DATA.NUM_WORKERS = 4
CFG.VAL.DATA.PIN_MEMORY = True

############################## Test Configuration ##############################
CFG.TEST = EasyDict()
CFG.TEST.INTERVAL = 1
CFG.TEST.DATA = EasyDict()
CFG.TEST.DATA.BATCH_SIZE = 32
CFG.TEST.DATA.NUM_WORKERS = 4
CFG.TEST.DATA.PIN_MEMORY = True

############################## Evaluation Configuration ##############################
CFG.EVAL = EasyDict()
CFG.EVAL.HORIZONS = [6, 12, 24, 48, 72, 120, 144, 168, 216]
CFG.EVAL.USE_GPU = True

