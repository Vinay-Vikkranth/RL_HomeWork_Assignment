"""
Configuration file for Cart-Pole Balance Task using SAC
OPTIMIZED FOR SPEED: ~30-60 minutes total (instead of 3-10 hours)
- Reduced timesteps: 500000 -> 100000 (5x faster)
- Smaller network: [256,256] -> [128,128]
- Reduced buffer size: 100000 -> 50000
"""
import os
import torch.nn as nn

# Environment settings
ENV_NAME = "cartpole"
ENV_TASK = "balance"  # Options: "balance", "balance_sparse", "swingup", "swingup_sparse"
ENV_DOMAIN = f"{ENV_NAME}_{ENV_TASK}"

# Training seeds
TRAIN_SEEDS = [0, 1, 2]

# Evaluation seed
EVAL_SEED = 10

# SAC Hyperparameters - OPTIMIZED FOR SPEED
SAC_HYPERPARAMS = {
    "learning_rate": 5e-4,  # Slightly higher for faster learning
    "buffer_size": 50000,  # Reduced from 100000 (faster)
    "learning_starts": 1000,
    "batch_size": 256,
    "tau": 0.005,
    "gamma": 0.99,
    "train_freq": 1,
    "gradient_steps": 1,
    "ent_coef": "auto",
    "target_update_interval": 1,
    "target_entropy": "auto",
    "use_sde": False,
    "sde_sample_freq": -1,
    "use_sde_at_warmup": False,
    "policy_kwargs": {
        "net_arch": [128, 128],  # Smaller network (faster) - reduced from [256, 256]
        "activation_fn": nn.ReLU
    }
}

# Training settings - OPTIMIZED FOR SPEED
TOTAL_TIMESTEPS = 100000  # Reduced from 500000 (5x faster! ~30-60 min total instead of 3-10 hours)
EVAL_FREQ = 10000  # Evaluate less frequently (reduced overhead)
N_EVAL_EPISODES = 5  # Fewer evaluation episodes (faster)

# Paths
RESULTS_DIR = "results"
MODELS_DIR = "models"
LOGS_DIR = "logs"
FIGURES_DIR = "figures"

# Create directories if they don't exist
for dir_path in [RESULTS_DIR, MODELS_DIR, LOGS_DIR, FIGURES_DIR]:
    os.makedirs(dir_path, exist_ok=True)

