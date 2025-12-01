"""
Evaluation script for trained Cart-Pole Balance agents
"""
import os
import numpy as np
from stable_baselines3 import SAC
from config import *
from create_env import create_cartpole_env
from utils import load_evaluation_results, save_evaluation_results
import pickle


def make_env(domain_name: str, seed: int = None):
    """Create environment function"""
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


def evaluate_agent(model_path: str, seed: int, n_episodes: int = 100):
    """
    Evaluate a trained agent.
    
    Args:
        model_path: Path to the trained model
        seed: Random seed for evaluation environment
        n_episodes: Number of evaluation episodes
        
    Returns:
        Dictionary with evaluation metrics
    """
    print(f"\nEvaluating model: {model_path}")
    print(f"Evaluation seed: {seed}")
    print(f"Number of episodes: {n_episodes}\n")
    
    # Load model
    model = SAC.load(model_path)
    
    # Create environment
    env = make_env(ENV_DOMAIN, seed=seed)()
    
    # Evaluate
    episode_rewards = []
    episode_lengths = []
    
    for episode in range(n_episodes):
        obs, _ = env.reset()
        done = False
        episode_reward = 0
        episode_length = 0
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward
            episode_length += 1
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        
        if (episode + 1) % 10 == 0:
            print(f"Episode {episode + 1}/{n_episodes}: "
                  f"Mean reward = {np.mean(episode_rewards):.2f} +/- {np.std(episode_rewards):.2f}")
    
    env.close()
    
    # Calculate statistics
    mean_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)
    mean_length = np.mean(episode_lengths)
    std_length = np.std(episode_lengths)
    
    results = {
        'seed': seed,
        'n_episodes': n_episodes,
        'episode_rewards': episode_rewards,
        'episode_lengths': episode_lengths,
        'mean_reward': mean_reward,
        'std_reward': std_reward,
        'mean_length': mean_length,
        'std_length': std_length,
        'min_reward': np.min(episode_rewards),
        'max_reward': np.max(episode_rewards)
    }
    
    print(f"\nEvaluation Results:")
    print(f"  Mean reward: {mean_reward:.2f} +/- {std_reward:.2f}")
    print(f"  Mean length: {mean_length:.2f} +/- {std_length:.2f}")
    print(f"  Min reward: {np.min(episode_rewards):.2f}")
    print(f"  Max reward: {np.max(episode_rewards):.2f}")
    
    return results


def main():
    """Main evaluation function"""
    print("Cart-Pole Balance Evaluation")
    print("="*60)
    print(f"Environment: {ENV_DOMAIN}")
    print(f"Evaluation seed: {EVAL_SEED}")
    print(f"Trained seeds to evaluate: {TRAIN_SEEDS}")
    print("="*60)
    
    evaluation_results = {}
    
    # Evaluate each trained model
    for train_seed in TRAIN_SEEDS:
        model_path = os.path.join(MODELS_DIR, f"sac_cartpole_seed_{train_seed}.zip")
        
        if not os.path.exists(model_path):
            print(f"\nWarning: Model not found at {model_path}")
            print("Please train the model first using train.py")
            continue
        
        results = evaluate_agent(model_path, EVAL_SEED, n_episodes=100)
        evaluation_results[train_seed] = results
        
        # Save individual evaluation results
        eval_results_path = os.path.join(RESULTS_DIR, f"final_eval_seed_{train_seed}.pkl")
        with open(eval_results_path, 'wb') as f:
            pickle.dump(results, f)
        print(f"Results saved to {eval_results_path}")
    
    # Save all evaluation results
    all_results_path = os.path.join(RESULTS_DIR, "all_evaluation_results.pkl")
    with open(all_results_path, 'wb') as f:
        pickle.dump(evaluation_results, f)
    print(f"\nAll evaluation results saved to {all_results_path}")
    
    print("\n" + "="*60)
    print("Evaluation completed!")
    print("="*60)


if __name__ == "__main__":
    main()

