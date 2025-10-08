"""
檔名：multi_agent_env_setup.py
功能：建立多智能體股市模擬環境
劇情比喻：
李大蝦搭建模擬股市，市場中有多個交易員同時行動
操作示意：
創建環境後，可看到環境狀態、Agent 數量
"""
import numpy as np

class MultiAgentStockEnv:
    def __init__(self, prices, n_agents=3, initial_cash=1000):
        self.prices = prices
        self.n_agents = n_agents
        self.initial_cash = initial_cash
        self.current_step = 0
        self.positions = [0]*n_agents
        self.cash = [initial_cash]*n_agents

    def reset(self):
        self.current_step = 0
        self.positions = [0]*self.n_agents
        self.cash = [self.initial_cash]*self.n_agents
        return self._get_obs()

    def _get_obs(self):
        return np.array([self.prices[self.current_step]]*self.n_agents)

prices = np.linspace(100, 110, 10)  # 模擬股價
env = MultiAgentStockEnv(prices)
obs = env.reset()
print("環境初始化完成")
print("初始觀察值:", obs)
print("Agent 數量:", env.n_agents)
