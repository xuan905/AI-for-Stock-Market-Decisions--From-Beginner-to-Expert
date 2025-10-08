"""
檔名：incremental_model_update.py
功能：線上增量更新 Q-Learning 模型參數
劇情比喻：
AI 隨市場變化調整策略，如交易員根據最新資訊修正決策
操作結果示意：
每次交易後列印當日動作、收益、累積資產
"""

import numpy as np
from rl_env_setup_real import RealStockEnv
import yfinance as yf

# 獲取股價
data = yf.download("AAPL", period="3mo", interval="1d")
prices = data['Close'].squeeze()

# 環境設定
env = RealStockEnv(prices, initial_cash=1000)
n_states = len(prices)
n_actions = env.action_space.n
q_table = np.zeros((n_states, n_actions))

alpha, gamma, epsilon = 0.1, 0.95, 0.2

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
    next_state = min(env.current_step, n_states-1)
    
    # 增量更新 Q-Table
    target = reward + gamma * np.max(q_table[next_state]) if not done else reward
    q_table[state, action] += alpha * (target - q_table[state, action])
    
    total_reward += reward
    total_assets = env.cash + env.position * prices[state]
    
    print(f"{state} | 動作: {action} | 當日收益: {reward:.2f} | 總資產: {total_assets:.2f}")
    state = next_state
