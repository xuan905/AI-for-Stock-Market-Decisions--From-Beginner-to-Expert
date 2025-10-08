"""
檔名：reward_risk_adjusted.py
功能：設計風險調整的 Reward Function
劇情比喻：
AI 學會衡量每次交易風險，避免衝動操作
"""

import numpy as np
import yfinance as yf
from rl_env_setup_real import RealStockEnv

# 下載股價
data = yf.download("AAPL", period="3mo", interval="1d")
prices = data['Close'].values

env = RealStockEnv(prices, initial_cash=1000.0)

n_states = len(prices)
n_actions = env.action_space.n
q_table = np.zeros((n_states, n_actions))

alpha = 0.1
gamma = 0.95
epsilon = 0.1
episodes = 10

for ep in range(episodes):
    obs, _ = env.reset()
    state = env.current_step
    done = False
    total_reward = 0.0

    while not done:
        # Epsilon-Greedy
        if np.random.rand() < epsilon:
            action = env.action_space.sample()
        else:
            action = np.argmax(q_table[state])

        next_obs, reward, done, _, _ = env.step(action)

        # 動態 reward: 懲罰過大虧損
        if reward < -10:
            reward *= 2  # 加重懲罰
        elif reward > 10:
            reward *= 1.2  # 適度加成盈利

        next_state = min(env.current_step, n_states-1)
        target = reward + gamma * np.max(q_table[next_state]) if not done else reward
        q_table[state, action] += alpha * (target - q_table[state, action])

        state = next_state
        total_reward += reward

    print(f"回合 {ep+1} 總回報: {total_reward:.2f}")

# 儲存 Q-Table
np.save("q_table_risk_adjusted.npy", q_table)
