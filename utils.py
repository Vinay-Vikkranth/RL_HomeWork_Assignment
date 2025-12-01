"""
Utility functions for the Cart-Pole Balance project
"""
import numpy as np
import os
from typing import Dict, List, Tuple
from stable_baselines3.common.callbacks import BaseCallback


class EvaluationCallback(BaseCallback):
    """
    Custom callback for evaluation during training.
    Records evaluation metrics at regular intervals.
    """
    def __init__(self, eval_env, eval_freq: int = 5000, n_eval_episodes: int = 10, verbose: int = 1):
        super(EvaluationCallback, self).__init__(verbose)
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.evaluation_results = []
        
    def _on_step(self) -> bool:
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            # Evaluate the agent
            episode_rewards = []
            episode_lengths = []
            
            for _ in range(self.n_eval_episodes):
                obs, _ = self.eval_env.reset()
                done = False
                episode_reward = 0
                episode_length = 0
                
                while not done:
                    action, _ = self.model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, _ = self.eval_env.step(action)
                    done = terminated or truncated
                    episode_reward += reward
                    episode_length += 1
                
                episode_rewards.append(episode_reward)
                episode_lengths.append(episode_length)
            
            mean_reward = np.mean(episode_rewards)
            std_reward = np.std(episode_rewards)
            mean_length = np.mean(episode_lengths)
            
            self.evaluation_results.append({
                'step': self.num_timesteps,
                'mean_reward': mean_reward,
                'std_reward': std_reward,
                'mean_length': mean_length,
                'episode_rewards': episode_rewards
            })
            
            if self.verbose > 0:
                print(f"Step {self.num_timesteps}: Mean reward = {mean_reward:.2f} +/- {std_reward:.2f}")
        
        return True


def load_evaluation_results(results_dir: str, seed: int) -> Dict:
    """
    Load evaluation results from saved file.
    """
    import pickle
    results_path = os.path.join(results_dir, f"eval_results_seed_{seed}.pkl")
    if os.path.exists(results_path):
        with open(results_path, 'rb') as f:
            return pickle.load(f)
    return None


def save_evaluation_results(results: Dict, results_dir: str, seed: int):
    """
    Save evaluation results to file.
    """
    import pickle
    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(results_dir, f"eval_results_seed_{seed}.pkl")
    with open(results_path, 'wb') as f:
        pickle.dump(results, f)


def create_env(domain_name: str, seed: int = None, render: bool = False):
    """
    Create and return a DeepMind Control Suite environment.
    
    Args:
        domain_name: Name of the domain (e.g., "cartpole_balance")
        seed: Random seed for reproducibility
        render: Whether to render the environment
        
    Returns:
        gymnasium environment
    """
    try:
        import gymnasium as gym
        env = gym.make(f"dm_control:{domain_name}-v1", render_mode="human" if render else None)
    except Exception as e:
        # Fallback method using dm_control directly
        from dm_control import suite
        from dm_control.rl import control
        from dm_control.suite import cartpole
        import numpy as np
        
        # Parse domain name
        parts = domain_name.split("_")
        domain = parts[0]
        task = "_".join(parts[1:])
        
        # Create environment
        env = suite.load(domain, task, task_kwargs={'random': seed})
        
        # Wrap for gymnasium-like interface
        from gymnasium.wrappers import FlattenObservation
        from dm_control import suite
        from dm2gym import DMControlEnv
        
        env = DMControlEnv(domain=domain, task=task, seed=seed)
    
    if seed is not None:
        env.reset(seed=seed)
    
    return env

