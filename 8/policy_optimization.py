"""
檔名：policy_optimization.py
功能：調整 Q-Learning 策略，提高穩定性
劇情比喻：
像棋手復盤，調整策略以減少失誤
"""

import numpy as np
import yfinance as yf
from rl_env_setup_real import RealStockEnv

data = yf.download("AAPL", period="3mo", interval="1d")
prices = data['Close'].values
env = RealStockEnv(prices, initial_cash=1000.0)

n_states = len(prices)
n_actions = env.action_space.n
q_table = np.zeros((n_states, n_actions))
alpha = 0.1
gamma = 0.95
epsilon = 0.2
epsilon_decay = 0.99
episodes = 20

for ep in range(episodes):
    obs, _ = env.reset()
    state = env.current_step
    done = False
    total_reward = 0.0

    while not done:
        if np.random.rand() < epsilon:
            action = env.action_space.sample()
        else:
            action = np.argmax(q_table[state])

        next_obs, reward, done, _, _ = env.step(action)
        next_state = min(env.current_step, n_states-1)
        q_table[state, action] += alpha * (reward + gamma*np.max(q_table[next_state]) - q_table[state, action])
        state = next_state
        total_reward += reward

    epsilon *= epsilon_decay
    print(f"回合 {ep+1} 總回報: {total_reward:.2f} | ε: {epsilon:.3f}")
