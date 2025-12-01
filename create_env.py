"""
Environment creation utilities for DeepMind Control Suite
"""
import numpy as np
from typing import Optional
from env_wrapper import DMC2Gym
from gymnasium.wrappers import TimeLimit, FlattenObservation
import gymnasium as gym


def create_cartpole_env(seed: Optional[int] = None, task: str = "balance", max_episode_steps: int = 1000):
    """
    Create a cartpole environment from DeepMind Control Suite.
    
    Args:
        seed: Random seed for reproducibility
        task: Task name ("balance", "balance_sparse", "swingup", "swingup_sparse")
        max_episode_steps: Maximum steps per episode
        
    Returns:
        Gymnasium-compatible environment
    """
    # Try different methods to create the environment
    
    # Method 1: Try gymnasium dm_control wrapper
    try:
        domain_task = f"cartpole_{task}"
        env = gym.make(f"dm_control:{domain_task}-v1")
        if seed is not None:
            env.reset(seed=seed)
        if max_episode_steps:
            env = TimeLimit(env, max_episode_steps=max_episode_steps)
        return env
    except Exception as e:
        print(f"Method 1 failed: {e}")
    
    # Method 2: Try dm2gym
    try:
        from dm2gym import DMControlEnv
        env = DMControlEnv(domain="cartpole", task=task, seed=seed)
        if max_episode_steps:
            env = TimeLimit(env, max_episode_steps=max_episode_steps)
        return env
    except Exception as e:
        print(f"Method 2 failed: {e}")
    
    # Method 3: Direct dm_control with custom wrapper
    try:
        from dm_control import suite
        import numpy as np
        
        # Create random state from seed for dm_control
        if seed is not None:
            random_state = np.random.RandomState(seed)
            task_kwargs = {'random': random_state}
        else:
            task_kwargs = {}
        
        dmc_env = suite.load("cartpole", task, task_kwargs=task_kwargs)
        env = DMC2Gym(dmc_env)
        env._seed = seed  # Store seed for reference
        
        if max_episode_steps:
            env = TimeLimit(env, max_episode_steps=max_episode_steps)
        
        # Flatten observation if it's a dict
        if hasattr(env, 'observation_space') and isinstance(env.observation_space, gym.spaces.Dict):
            env = FlattenObservation(env)
        
        return env
    except Exception as e:
        print(f"Method 3 failed: {e}")
        raise RuntimeError(f"Failed to create environment with all methods. Last error: {e}")


if __name__ == "__main__":
    # Test environment creation
    print("Testing environment creation...")
    env = create_cartpole_env(seed=0, task="balance")
    print(f"Environment created successfully!")
    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")
    
    # Test reset and step
    obs, info = env.reset()
    print(f"Reset successful. Observation shape: {obs.shape}")
    
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    print(f"Step successful. Reward: {reward}")
    
    env.close()
    print("Environment test completed!")

