"""
功能：使用真實 AAPL (Apple) 股價資料進行 Q-Learning 訓練
概念：Agent 從真實市場數據中學習買進賣出的最佳時機
劇情比喻：李大蝦讓 AI 接觸真實市場，從蘋果股票中練功學買賣節奏
"""

import numpy as np
import pandas as pd
import yfinance as yf
import gymnasium as gym
from gymnasium import spaces

# === Step 1. 建立真實資料 ===
data = yf.download("AAPL", period="3mo", interval="1d")  # 至少50筆
prices = data['Close'].values
print(f"📈 已取得 {len(prices)} 筆 AAPL 收盤價資料")

# === Step 2. 建立環境 ===
class RealStockEnv(gym.Env):
    def __init__(self, prices):
        super().__init__()
        self.prices = prices
        self.action_space = spaces.Discrete(3)  # 0:賣, 1:持有, 2:買
        self.observation_space = spaces.Box(low=0, high=np.max(prices), shape=(1,), dtype=np.float32)
        self.reset()

    def reset(self, seed=None, options=None):
        self.current_step = 0
        self.position = 0  # 0 = 無持股, 1 = 持股
        self.cash = 1000.0          # 初始現金
        self.initial_cash = self.cash  # 儲存初始現金
        return np.array([self.prices[self.current_step]]), {}

    def step(self, action):
        price = self.prices[self.current_step]
        reward = 0

        # 買
        if action == 2 and self.position == 0:
            self.position = 1
            self.cash -= price

        # 賣
        elif action == 0 and self.position == 1:
            reward = price - self.buy_price
            self.cash += price
            self.position = 0

        # 更新持股成本
        if self.position == 1:
            self.buy_price = price

        self.current_step += 1
        done = self.current_step >= len(self.prices)
        obs = np.array([self.prices[self.current_step - 1]]) if not done else np.array([0])
        return obs, reward, done, False, {}

# === Step 3. 建立 Q-Learning 模型 ===
env = RealStockEnv(prices)
n_actions = env.action_space.n
n_states = 20  # 將價格離散化成 20 段
q_table = np.zeros((n_states, n_actions))

def discretize(price):
    min_p, max_p = np.min(prices), np.max(prices)
    idx = int((price - min_p) / (max_p - min_p) * n_states)
    return max(0, min(n_states - 1, idx))

alpha = 0.1
gamma = 0.95
epsilon = 0.1
episodes = 200

# === Step 4. 訓練 ===
for ep in range(episodes):
    obs, _ = env.reset()
    done = False
    total_reward = 0
    while not done:
        state = discretize(obs[0])
        # ε-貪婪策略
        if np.random.rand() < epsilon:
            action = env.action_space.sample()
        else:
            action = np.argmax(q_table[state])
        next_obs, reward, done, _, _ = env.step(action)
        next_state = discretize(next_obs[0])
        q_table[state, action] += alpha * (reward + gamma * np.max(q_table[next_state]) - q_table[state, action])
        total_reward += reward
        obs = next_obs
    if (ep + 1) % 20 == 0:
        print(f"第 {ep+1:3d} 回合訓練結束，總報酬: {float(total_reward):.2f}")

# === Step 5. 結果檢視 ===
print("\n🏁 Q-Table 前5行：")
print(q_table[:5])
