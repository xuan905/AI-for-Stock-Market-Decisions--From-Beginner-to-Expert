"""
檔名：evaluate_rl_performance.py
功能：評估強化學習模型表現，畫收益曲線
劇情比喻：
李大蝦檢視 AI 表現，了解哪些策略最穩定盈利。
"""

import numpy as np
import matplotlib.pyplot as plt
from rl_env_setup_real import RealStockEnv

prices = np.linspace(100, 120, 50)
env = RealStockEnv(prices)
q_table = np.load("q_table.npy")

state = env.current_step
done = False
total_rewards = []
actions_taken = []

while not done:
    action = np.argmax(q_table[state])
    obs, reward, done, _, _ = env.step(action)
    state = env.current_step
    total_rewards.append(reward)
    actions_taken.append(action)

plt.plot(np.cumsum(total_rewards))
plt.xlabel("步數")
plt.ylabel("累積收益")
plt.title("RL Agent 累積收益曲線")
plt.show()
