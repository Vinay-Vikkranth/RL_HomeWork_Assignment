# Cart-Pole Balance using SAC (Soft Actor-Critic)

This project implements an actor-critic continuous control method (SAC) to learn to balance the cart-pole using the DeepMind Control Suite.

## Assignment Requirements

- **Method**: SAC (Soft Actor-Critic) - an off-policy actor-critic deep RL algorithm
- **Task**: Cart-pole balance (pole starts near upright)
- **Training seeds**: 0, 1, 2
- **Evaluation seed**: 10
- **Learning curve**: Mean ± std for training and evaluation results

## Project Structure

```
.
├── main.py              # Main workflow script
├── train.py             # Training script
├── evaluate.py          # Evaluation script
├── plot_results.py      # Plotting script for learning curves
├── config.py            # Configuration and hyperparameters
├── utils.py             # Utility functions
├── env_wrapper.py       # DeepMind Control Suite environment wrapper
├── requirements.txt     # Python dependencies
├── README.md           # This file
├── models/             # Saved trained models
├── results/            # Training and evaluation results
├── logs/               # TensorBoard logs
└── figures/            # Generated plots
```

## Installation

1. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

**Note**: If you encounter issues with `dm_control`, you may need to install MuJoCo separately:
- Windows: Download MuJoCo from https://mujoco.org/download
- Linux/Mac: `pip install mujoco`

Alternatively, you can use the `gymnasium[dm-control]` package which should handle dependencies automatically.

## Usage

### Complete Workflow (Train + Evaluate + Plot)

Run all steps in sequence:
```bash
python main.py --mode all
```

### Individual Steps

1. **Training** (trains models with seeds 0, 1, 2):
```bash
python main.py --mode train
# or
python train.py
```

2. **Evaluation** (evaluates trained models with seed 10):
```bash
python main.py --mode evaluate
# or
python evaluate.py
```

3. **Plotting** (generates learning curves):
```bash
python main.py --mode plot
# or
python plot_results.py
```

## Method: SAC (Soft Actor-Critic)

### Algorithm Overview

SAC (Soft Actor-Critic) is an off-policy actor-critic deep RL algorithm that:

1. **Uses entropy regularization**: Maximizes both expected return and entropy, encouraging exploration
2. **Off-policy learning**: Can reuse past experience efficiently
3. **Continuous action spaces**: Naturally handles continuous control tasks
4. **Double Q-learning**: Uses two Q-networks to reduce overestimation bias
5. **Reparameterization trick**: Uses reparameterized policy for stable gradients

### Key Components

- **Actor (Policy Network)**: Outputs mean and standard deviation of action distribution
- **Critic (Q-Networks)**: Two Q-networks to estimate state-action values
- **Target Networks**: Soft-updated target networks for stable learning
- **Replay Buffer**: Stores and samples past experiences

### Hyperparameters

The hyperparameters used in this implementation are defined in `config.py`:

- **Learning rate**: 3e-4
- **Buffer size**: 100,000
- **Batch size**: 256
- **Tau (soft update coefficient)**: 0.005
- **Gamma (discount factor)**: 0.99
- **Network architecture**: [256, 256] hidden layers with ReLU activation
- **Entropy coefficient**: Auto-tuned
- **Total timesteps**: 500,000 per seed

## Training Details

- **Environment**: DeepMind Control Suite - Cart-pole balance task
- **Training seeds**: 0, 1, 2 (three independent training runs)
- **Evaluation frequency**: Every 5,000 steps during training
- **Evaluation episodes**: 10 episodes per evaluation checkpoint

## Evaluation Details

- **Evaluation seed**: 10 (fixed for all models)
- **Evaluation episodes**: 100 episodes per model
- **Deterministic policy**: Uses deterministic actions (mean of policy distribution)

## Results

After running the complete workflow, you will find:

1. **Trained models**: `models/sac_cartpole_seed_{0,1,2}.zip`
2. **Training results**: `results/eval_results_seed_{0,1,2}.pkl`
3. **Evaluation results**: `results/final_eval_seed_{0,1,2}.pkl`
4. **Learning curves**: `figures/learning_curve.png` and `figures/learning_curve_individual.png`
5. **TensorBoard logs**: `logs/seed_{0,1,2}/` (view with `tensorboard --logdir logs`)

## Learning Curve

The learning curve plot shows:
- **Training curve**: Mean reward ± std across the three training seeds
- **Evaluation points**: Final evaluation results (mean ± std) using seed 10
- **X-axis**: Training steps
- **Y-axis**: Episode reward

## Reproducibility

All random seeds are fixed for reproducibility:
- Training environments use seeds 0, 1, 2
- Evaluation environment uses seed 10
- Model initialization uses respective training seeds

## References

- Haarnoja, T., et al. (2018). Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor. ICML.
- Stable-Baselines3: https://stable-baselines3.readthedocs.io/
- DeepMind Control Suite: https://github.com/deepmind/dm_control

## Notes

- This implementation uses Stable-Baselines3 for the SAC algorithm
- The environment wrapper converts DeepMind Control Suite format to Gymnasium format
- Training may take several hours depending on your hardware
- Results can be visualized with TensorBoard: `tensorboard --logdir logs`

