"""
檔名：q_learning_agent.py
功能：實作簡單 Q-Learning 策略
劇情比喻：
AI 嘗試每個行動，記錄收益，找出最賺錢策略。
"""

import numpy as np
from rl_env_setup_real import RealStockEnv

prices = np.linspace(100, 120, 50)  # 範例股價
env = RealStockEnv(prices)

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
    total_reward = 0

    while not done:
        if np.random.rand() < epsilon:
            action = env.action_space.sample()
        else:
            action = np.argmax(q_table[state])

        next_obs, reward, done, _, _ = env.step(action)
        next_state = min(env.current_step, n_states-1)

        q_table[state, action] += alpha * (reward + gamma*np.max(q_table[next_state]) - q_table[state, action])
        state = next_state
        total_reward += reward

    print(f"回合 {ep+1} 總收益: {total_reward:.2f}")
