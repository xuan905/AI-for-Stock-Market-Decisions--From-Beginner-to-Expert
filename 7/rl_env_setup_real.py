"""
檔名：rl_env_setup_real.py
功能：建立股市模擬交易環境（簡單買賣股價）
劇情比喻：
李大蝦搭建虛擬股市，AI 可以自由下單試錯。
"""

import numpy as np
import gym
from gym import spaces

class RealStockEnv(gym.Env):
    """簡單股市環境，支援買、賣、持有"""
    def __init__(self, prices, initial_cash=1000.0):
        super().__init__()
        self.prices = prices
        self.n_steps = len(prices)
        self.initial_cash = initial_cash
        self.action_space = spaces.Discrete(3)  # 0=賣,1=持有,2=買
        self.observation_space = spaces.Box(low=0, high=np.max(prices)*2,
                                            shape=(1,), dtype=np.float32)
        self.reset()

    def reset(self):
        self.current_step = 0
        self.cash = self.initial_cash
        self.position = 0  # 0=空手,1=持股
        self.entry_price = 0.0
        obs = np.array([self.prices[self.current_step]])
        return obs, {}

    def step(self, action):
        price = self.prices[self.current_step]
        reward = 0.0

        # 買入
        if action == 2 and self.position == 0:
            self.position = 1
            self.entry_price = price
            self.cash -= price
        # 賣出
        elif action == 0 and self.position == 1:
            self.position = 0
            reward = price - self.entry_price
            self.cash += price

        # 持有，reward 取決於持股浮動
        if self.position == 1:
            reward = price - self.entry_price

        self.current_step += 1
        done = self.current_step >= self.n_steps
        obs = np.array([self.prices[self.current_step-1]])
        return obs, reward, done, {}, {}
