"""
檔名：train_rl_simulation_smart_advanced.py
功能：升級版 Q-Learning 訓練 Agent（動態 reward + 止損止盈 + ε decay）
劇情比喻：
AI 觀察過去股價漲跌，累積經驗，學會預測市場節奏，並控制風險
"""

import numpy as np
import yfinance as yf
from rl_env_setup_real import RealStockEnv

# --------------------------
# 1️⃣ 下載股價資料
# --------------------------
data = yf.download("AAPL", period="3mo", interval="1d")
prices = data['Close'].values
print(f"📈 已取得 {len(prices)} 筆 AAPL 收盤價資料")

# --------------------------
# 2️⃣ 建立環境
# --------------------------
initial_cash = 1000.0
env = RealStockEnv(prices, initial_cash=initial_cash)

n_states = len(prices)
n_actions = env.action_space.n

# --------------------------
# 3️⃣ Q-Table 初始化
# --------------------------
q_table = np.zeros((n_states, n_actions))
alpha = 0.1         # 學習率
gamma = 0.95        # 折扣率
epsilon_max = 0.3   # 初始探索率
epsilon_min = 0.05  # 最小探索率
epsilon_decay = 0.98
episodes = 500       # 訓練回合數

# 止損止盈設定
stop_loss_pct = -0.02  # 當日跌幅超過 -2% 強制賣出
take_profit_pct = 0.03  # 當日漲幅超過 +3% 強制賣出

# --------------------------
# 4️⃣ Q-Learning 訓練（動態 reward + 止損止盈 + ε decay）
# --------------------------
epsilon = epsilon_max

for ep in range(episodes):
    obs, _ = env.reset()
    state = env.current_step
    done = False
    total_reward = 0.0
    daily_rewards = []

    while not done:
        # ----------------------
        # 計算昨日漲幅訊號
        # ----------------------
        if state > 0:
            pct_change = (prices[state] - prices[state-1]) / prices[state-1]
        else:
            pct_change = 0.0

        # ----------------------
        # Epsilon-Greedy 策略 + 歷史訊號修正
        # ----------------------
        if np.random.rand() < epsilon:
            action = env.action_space.sample()
        else:
            action = np.argmax(q_table[state])
            # 智能修正：止損止盈
            if env.position == 1 and pct_change <= stop_loss_pct:
                action = 0  # 強制賣出
            elif env.position == 1 and pct_change >= take_profit_pct:
                action = 0  # 強制賣出
            elif pct_change > 0.01 and env.position == 0:
                action = 2  # 買入
            elif pct_change < -0.01 and env.position == 1:
                action = 0  # 賣出

        # ----------------------
        # 執行動作
        # ----------------------
        next_obs, reward, done, _, _ = env.step(action)
        next_state = min(env.current_step, n_states - 1)

        # ----------------------
        # 動態 reward：加上風險調整（每日波動成本）
        # ----------------------
    # 動態 reward：加上風險調整（每日波動成本）
        volatility_cost = float(abs(prices[state] - prices[state-1]) * 0.1) if state > 0 else 0.0
        adjusted_reward = float(reward) - volatility_cost


        # ----------------------
        # Q-Learning 更新
        # ----------------------
        target = adjusted_reward + gamma * np.max(q_table[next_state]) if not done else adjusted_reward
        q_table[state, action] += alpha * (target - q_table[state, action])

        state = next_state
        total_reward += adjusted_reward
        daily_rewards.append(adjusted_reward)

    # ----------------------
    # 每回合列印
    # ----------------------
    print(f"回合 {ep+1:3d} 訓練完成 | 總回報: {total_reward:.2f} | 平均每日收益: {np.mean(daily_rewards):.2f} | ε: {epsilon:.3f}")

    # ----------------------
    # ε decay
    # ----------------------
    epsilon = max(epsilon_min, epsilon * epsilon_decay)

# --------------------------
# 5️⃣ 訓練完成，存檔 Q-Table
# --------------------------
np.save("q_table_smart_advanced.npy", q_table)
print("🏁 升級版 Q-Learning Agent 訓練完成，Q-Table 已儲存")

# --------------------------
# 6️⃣ 最終資產列印
# --------------------------
total_assets = float(env.cash) + float(env.position * prices[-1])
print("\n=== RL Agent 升級訓練結果 ===")
print(f"初始現金: {float(env.initial_cash):.2f}")
print(f"最終持倉狀態: {'持股' if env.position==1 else '空手'}")
print(f"最終現金: {float(env.cash):.2f}")
print(f"最終總資產: {total_assets:.2f}")
