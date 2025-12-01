"""
Environment wrapper for DeepMind Control Suite
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, Any, Optional


class DMC2Gym(gym.Env):
    """
    Wrapper to convert DeepMind Control Suite environment to Gymnasium format
    """
    def __init__(self, dmc_env):
        self.dmc_env = dmc_env
        self.viewer = None
        
        # Extract observation and action specs
        obs_spec = dmc_env.observation_spec()
        action_spec = dmc_env.action_spec()
        
        # Flatten observation space
        obs_dim = sum([np.prod(obs_spec[k].shape) for k in obs_spec.keys()])
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32
        )
        
        # Action space
        self.action_space = spaces.Box(
            low=action_spec.minimum[0],
            high=action_spec.maximum[0],
            shape=action_spec.shape,
            dtype=np.float32
        )
        
    def _flatten_obs(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        """Flatten dictionary observation to numpy array"""
        return np.concatenate([obs[k].flatten() for k in sorted(obs.keys())])
    
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None):
        """Reset the environment"""
        timestep = self.dmc_env.reset()
        obs = self._flatten_obs(timestep.observation)
        info = {}
        return obs.astype(np.float32), info
    
    def step(self, action: np.ndarray):
        """Step the environment"""
        timestep = self.dmc_env.step(action)
        
        obs = self._flatten_obs(timestep.observation)
        reward = float(timestep.reward) if timestep.reward else 0.0
        terminated = timestep.last()
        truncated = False  # DMC doesn't have truncation concept
        
        info = {}
        return obs.astype(np.float32), reward, terminated, truncated, info
    
    def render(self, mode='human'):
        """Render the environment"""
        return self.dmc_env.physics.render()
    
    def close(self):
        """Close the environment"""
        if self.viewer is not None:
            self.viewer = None

