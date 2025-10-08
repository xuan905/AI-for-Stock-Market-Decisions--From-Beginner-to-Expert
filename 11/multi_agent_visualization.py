"""
檔名：multi_agent_visualization.py
功能：可視化多智能體交易資產、互動結果
劇情比喻：
直觀呈現不同 Agent 的累積收益、交易行為與互動影響
操作示意：
繪製每個 Agent 的總資產曲線
"""
import matplotlib.pyplot as plt
import numpy as np
from multi_agent_env_setup import MultiAgentStockEnv

prices = np.linspace(100,110,10)
n_agents = 3
env = MultiAgentStockEnv(prices, n_agents=n_agents)
obs = env.reset()

# 模擬簡單累積資產
assets = np.zeros((len(prices), n_agents))
for t in range(len(prices)):
    for i in range(n_agents):
        # 隨機行動
        action = np.random.choice([0,1,2])
        env.positions[i] = action if action==2 else 0
        env.cash[i] -= (prices[t]*action if action==2 else 0)
        assets[t,i] = env.cash[i] + env.positions[i]*prices[t]

for i in range(n_agents):
    plt.plot(assets[:,i], label=f"Agent {i}")
plt.title("多智能體累積資產")
plt.xlabel("時間步")
plt.ylabel("總資產")
plt.legend()
plt.show()
