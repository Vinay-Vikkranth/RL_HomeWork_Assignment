"""
Training script for Cart-Pole Balance using SAC (Soft Actor-Critic)
"""
import os
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from gymnasium.wrappers import FlattenObservation
import gymnasium as gym
from config import *
from utils import EvaluationCallback, save_evaluation_results
from create_env import create_cartpole_env


def make_env(domain_name: str, seed: int = None):
    """Create environment function for vectorized environments"""
    def _init():
        # Parse domain name to get task
        parts = domain_name.split("_")
        if len(parts) >= 2:
            task = "_".join(parts[1:])  # e.g., "balance" from "cartpole_balance"
        else:
            task = "balance"  # default
        
        env = create_cartpole_env(seed=seed, task=task, max_episode_steps=1000)
        return env
    return _init


def train_agent(seed: int, domain_name: str = ENV_DOMAIN):
    """
    Train a SAC agent on the cart-pole balance task.
    
    Args:
        seed: Random seed for reproducibility
        domain_name: Name of the environment domain
        
    Returns:
        Trained model and evaluation results
    """
    print(f"\n{'='*60}")
    print(f"Training with seed {seed}")
    print(f"{'='*60}\n")
    
    # Create environment
    env = make_env(domain_name, seed=seed)()
    
    # Create evaluation environment
    eval_env = make_env(domain_name, seed=EVAL_SEED)()
    
    # Create evaluation callback
    eval_callback = EvaluationCallback(
        eval_env=eval_env,
        eval_freq=EVAL_FREQ,
        n_eval_episodes=N_EVAL_EPISODES,
        verbose=1
    )
    
    # Create checkpoint callback
    checkpoint_callback = CheckpointCallback(
        save_freq=EVAL_FREQ,
        save_path=os.path.join(MODELS_DIR, f"seed_{seed}"),
        name_prefix="checkpoint",
        save_replay_buffer=True,
        save_vecnormalize=True
    )
    
    # Create model
    model = SAC(
        "MlpPolicy",
        env,
        **SAC_HYPERPARAMS,
        verbose=1,
        tensorboard_log=os.path.join(LOGS_DIR, f"seed_{seed}"),
        seed=seed
    )
    
    # Train the model
    print(f"Starting training for {TOTAL_TIMESTEPS} timesteps...")
    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=[eval_callback, checkpoint_callback],
        progress_bar=True
    )
    
    # Save final model
    final_model_path = os.path.join(MODELS_DIR, f"sac_cartpole_seed_{seed}.zip")
    model.save(final_model_path)
    print(f"\nModel saved to {final_model_path}")
    
    # Save evaluation results
    eval_results = {
        'seed': seed,
        'evaluation_results': eval_callback.evaluation_results,
        'hyperparameters': SAC_HYPERPARAMS,
        'total_timesteps': TOTAL_TIMESTEPS
    }
    save_evaluation_results(eval_results, RESULTS_DIR, seed)
    
    env.close()
    eval_env.close()
    
    return model, eval_results


def main():
    """Main training function"""
    print("Cart-Pole Balance Training using SAC")
    print("="*60)
    print(f"Environment: {ENV_DOMAIN}")
    print(f"Training seeds: {TRAIN_SEEDS}")
    print(f"Total timesteps per seed: {TOTAL_TIMESTEPS}")
    print(f"Hyperparameters: {SAC_HYPERPARAMS}")
    print("="*60)
    
    # Train for each seed
    for seed in TRAIN_SEEDS:
        train_agent(seed)
    
    print("\n" + "="*60)
    print("Training completed for all seeds!")
    print("="*60)


if __name__ == "__main__":
    main()

