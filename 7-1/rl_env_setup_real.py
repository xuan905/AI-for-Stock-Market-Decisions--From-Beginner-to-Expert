"""
檔名：rl_env_setup_real.py
功能：建立真實股價股市交易環境
劇情比喻：
李大蝦建立模擬交易環境，AI 在環境中觀察股市節奏
"""

import numpy as np
import yfinance as yf
from gymnasium import Env, spaces

# 下載真實股價
data = yf.download("AAPL", period="3mo", interval="1d")
prices = data['Close'].values
print(f"📈 已取得 {len(prices)} 筆 AAPL 收盤價資料")

class RealStockEnv(Env):
    def __init__(self, prices, initial_cash=1000.0):  # ✅ 新增 initial_cash 參數
        super().__init__()
        self.prices = prices
        self.action_space = spaces.Discrete(3)  # 0=賣,1=持有,2=買
        self.observation_space = spaces.Box(low=0, high=np.max(prices), shape=(1,), dtype=np.float32)
        self.initial_cash = float(initial_cash)  # 儲存初始現金
        self.reset()

    def reset(self, seed=None, options=None):
        self.current_step = 0
        self.position = 0
        self.cash = float(self.initial_cash)  # 每次重置時，把 cash 設為初始現金
        self.buy_price = 0.0
        return np.array([self.prices[self.current_step]]), {}

    def step(self, action):
        price = self.prices[self.current_step]
        reward = 0.0
        if action == 2 and self.position == 0:  # 買
            self.position = 1
            self.cash -= price
            self.buy_price = price
        elif action == 0 and self.position == 1:  # 賣
            reward = price - self.buy_price
            self.cash += price
            self.position = 0
        self.current_step += 1
        done = self.current_step >= len(self.prices)
        obs = np.array([self.prices[self.current_step-1]]) if not done else np.array([0.0])
        return obs, float(reward), done, False, {}
