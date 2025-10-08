"""
檔名：agent_interaction.py
功能：設定多個 AI Agent 的行為規則
劇情比喻：
每個 AI Agent 如都市交易員，互相競爭、協作或觀察對手
操作示意：
輸出每個 Agent 的初始現金與持股狀態
"""
import numpy as np
from multi_agent_env_setup import MultiAgentStockEnv

env = MultiAgentStockEnv(np.linspace(100,110,10), n_agents=3)
obs = env.reset()

# 簡單策略：隨機買賣
actions = np.random.choice([0,1,2], size=env.n_agents)  # 0賣,1持有,2買
print("初始現金:", env.cash)
print("初始持股:", env.positions)
print("每個 Agent 行動:", actions)
