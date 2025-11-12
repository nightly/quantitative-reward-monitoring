import numpy as np
import random
import time
from loguru import logger
from gymnasium.wrappers import RecordEpisodeStatistics, RecordVideo

from .convergence import *

"""
brief: Tabular Q-learning
"""
class QLearningAgent:
    def __init__(self, env, video_dir = None, learning_rate=0.01, discount_factor=0.9, epsilon=1.0, epsilon_decay=0.9985, min_epsilon=0.05):
        if video_dir == None:
            self.env = env
        else:
            self.env = RecordVideo(env, video_folder=video_dir, episode_trigger=lambda ep: ep % 100 == 0)
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        
        self.action_space = self.env.action_space.n
        self.state_space = self.env.observation_space.n
        
        self.q_table = np.zeros((self.state_space, self.action_space))

    def choose_action(self, state):
        if random.uniform(0, 1) < self.epsilon:
            return self.env.action_space.sample()  # Explore action space
        else:
            return np.argmax(self.q_table[state])  # Exploit learned values
    
    def update_q_table(self, state, action, reward, next_state, done: bool):
        best_next_action = np.argmax(self.q_table[next_state])
        td_target = reward + (0.0 if done else self.discount_factor * self.q_table[next_state, best_next_action])
        td_error = td_target - self.q_table[state, action]
        self.q_table[state, action] += self.learning_rate * td_error
    
    def train(self, episodes=1000, max_steps_per_episode=100, display_interval=100, *, seed=42):
        """
        :return converged_time: in seconds 
        """
        rewards_per_episode = []
        task_completion_per_episode = []
        converged_time = 0
        converged_ep = 0
        start_time = time.perf_counter()
        converged = False
        for episode in range(episodes):
            state, _ = self.env.reset(seed=seed)
            final_task_completion = -999
            ep_return = 0.0

            for i in range(max_steps_per_episode):
                action = self.choose_action(state)
                next_state, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated or (i==max_steps_per_episode-1)

                self.update_q_table(state, action, reward, next_state, done)
                state = next_state
                ep_return += reward
                if done:
                    final_task_completion = info["task_completion"]
                    task_completion_per_episode.append(info["task_completion"])
                    break
            
            self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)
            rewards_per_episode.append(ep_return)
            if (episode+1)%display_interval==0:
                if done:
                    logger.info(f"""Episode: {episode + 1}, Reward: {ep_return:.2f}, Task Completion: {final_task_completion:.2f}%, Epsilon: {self.epsilon:.2f} """)
                else:
                    logger.info(f"""Episode: {episode + 1}, Reward: {ep_return:.2f}, Epsilon: {self.epsilon:.2f} """)
            if not converged:
                if has_converged_ema(rewards_per_episode):
                    end_time = time.perf_counter()
                    converged_time = round(end_time-start_time, 2)
                    converged_ep = episode
                    logger.info(f"Converges at episode {converged_ep} with {converged_time} seconds")
                    converged = True

        return rewards_per_episode, task_completion_per_episode, converged_ep, converged_time
    
    def test(self, episodes=10, max_steps_per_episode=100, *, seed=42):
        for episode in range(episodes):
            state, _ = self.env.reset(seed=seed)
            final_reward = -999 # should use ep_return here, too (not just termainal timestep).
            final_task_completion = -1 
            for i in range(max_steps_per_episode):
                self.env.render()
                action = np.argmax(self.q_table[state])
                next_state, reward, terminated, truncated, info = self.env.step(action)
                state = next_state
                done = terminated or truncated or (i==max_steps_per_episode-1)

                final_reward = reward
                final_task_completion = info["task_completion"]

                if done:
                    break
            
            logger.info(f"Test Episode: {episode + 1}, Reward: {final_reward:.2f}, Task Completion: {final_task_completion}")
        self.env.close()
 