"""
檔名：marl_training.py
功能：多智能體強化學習訓練
劇情比喻：
AI Agents 在市場中互動、學習如何在競爭環境下獲利
操作示意：
每回合訓練後，顯示 Agent 總資產
"""
import numpy as np
from multi_agent_env_setup import MultiAgentStockEnv

prices = np.linspace(100,110,10)
n_agents = 3
env = MultiAgentStockEnv(prices, n_agents=n_agents)
n_actions = 3
q_tables = [np.zeros((len(prices), n_actions)) for _ in range(n_agents)]

alpha = 0.1
gamma = 0.95
epsilon = 0.1
episodes = 5

for ep in range(episodes):
    obs = env.reset()
    done = False
    while env.current_step < len(prices)-1:
        actions = []
        for i in range(n_agents):
            if np.random.rand() < epsilon:
                action = np.random.randint(0,n_actions)
            else:
                action = np.argmax(q_tables[i][env.current_step])
            actions.append(action)
            # 更新簡化 Q-Table
            reward = (prices[env.current_step+1] - prices[env.current_step]) * (1 if action==2 else -1 if action==0 else 0)
            q_tables[i][env.current_step, action] += alpha * (reward + gamma * np.max(q_tables[i][env.current_step]) - q_tables[i][env.current_step, action])
        env.current_step += 1
    total_assets = [env.cash[i] + env.positions[i]*prices[-1] for i in range(n_agents)]
    print(f"回合 {ep+1} 完成，Agent 總資產:", total_assets)
