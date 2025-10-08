"""
檔名：rl_strategy_enhancement.py
功能：強化學習策略升級，加入止損止盈與風險控制
劇情比喻：
李大蝦學會動態調整策略，保護本金
操作結果示意：
顯示訓練回合總回報與平均每日收益
"""

import numpy as np
from rl_env_setup_real import RealStockEnv
from data_feature_integration import data

prices = data['Close'].values
env = RealStockEnv(prices, initial_cash=1000.0)

n_states = len(prices)
n_actions = env.action_space.n
q_table = np.zeros((n_states, n_actions))

alpha = 0.1
gamma = 0.95
epsilon = 0.2
episodes = 30
stop_loss = -0.02
take_profit = 0.03

for ep in range(episodes):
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

        # 動態 reward 調整
        if env.position == 1:
            # 模擬止損止盈
            entry_price = env.last_buy_price if hasattr(env, 'last_buy_price') else prices[state]
            pct_change = (prices[state] - entry_price) / entry_price
            if pct_change <= stop_loss:
                reward -= 5.0  # 懲罰止損
            elif pct_change >= take_profit:
                reward += 5.0  # 獎勵止盈

        next_state = min(env.current_step, n_states - 1)
        target = reward + gamma * np.max(q_table[next_state]) if not done else reward
        q_table[state, action] += alpha * (target - q_table[state, action])

        state = next_state
        total_reward += reward

    epsilon *= 0.99  # ε decay
    print(f"回合 {ep+1:2d} 完成 | 總回報: {total_reward:.2f} | ε: {epsilon:.3f}")

np.save("q_table_rl_enhanced.npy", q_table)
print("🏁 RL 策略升級完成，Q-Table 已儲存")
