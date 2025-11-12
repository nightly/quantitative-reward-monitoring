import gymnasium as gym
import graphviz 

# Intended to track task_completion only
class MinimalRewardWrapper(gym.Wrapper):
    def __init__(self, env, max_steps_per_episode: int):
        super().__init__(env)
        self.max_steps_per_episode = max_steps_per_episode
        self.current_step = 0

    def extract_completion(self, obs, action) -> float:
         raise NotImplementedError

    def step(self, action):
        self.current_step += 1
        obs, reward, terminated, truncated, info = self.env.step(action)

        done = terminated or truncated or (self.current_step >= self.max_steps_per_episode)
        info["task_completion"] = -1
        if done:
            info["task_completion"] = self.extract_completion(obs, action)
        
        return obs, reward, terminated, truncated, info
    
    def reset(self, **kwargs):
        self.current_step = 0
        return self.env.reset(**kwargs)