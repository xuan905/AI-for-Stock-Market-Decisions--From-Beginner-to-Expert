"""
檔名：evaluate_rl_next_month_visual.py
功能：已訓練 Q-Learning Agent 模擬未來30個交易日每日買賣推理 + 可視化
劇情比喻：
李大蝦觀察 AI 在股市每日交易的決策，累積收益變化
"""

import numpy as np
import pandas as pd
import yfinance as yf
import datetime
import matplotlib.pyplot as plt
from rl_env_setup_real import RealStockEnv

# --------------------------
# 1️⃣ 設定今天日期，抓取歷史股價
# --------------------------
today = datetime.date.today()
history_data = yf.download("AAPL", period="3mo", interval="1d")
prices = history_data['Close'].values

# --------------------------
# 2️⃣ 模擬未來30個交易日股價
#    - 簡單假設：以最後一天歷史價格為基準，加隨機波動
# --------------------------
future_dates = pd.bdate_range(start=today + pd.Timedelta(days=1), periods=30)
last_price = prices[-1]
np.random.seed(42)  # 保持結果可重現
future_prices = last_price * (1 + 0.01 * np.random.randn(len(future_dates)))

# --------------------------
# 3️⃣ 建立模擬環境
# --------------------------
initial_cash = 1000.0
env = RealStockEnv(future_prices, initial_cash=initial_cash)

# --------------------------
# 4️⃣ 載入已訓練 Q-Table
# --------------------------
q_table = np.load("q_table_smart_advanced.npy")
n_states = len(future_prices)
action_map = {0:"賣",1:"持有",2:"買"}
epsilon = 0.2  # 20% 機率隨機探索

# --------------------------
# 5️⃣ 模擬每日交易
# --------------------------
obs, _ = env.reset()
state = env.current_step
done = False
daily_results = []

while not done:
    # epsilon-greedy 隨機探索
    if np.random.rand() < epsilon:
        action = env.action_space.sample()
    else:
        action = np.argmax(q_table[state]) if state < q_table.shape[0] else 1

    next_obs, reward, done, _, _ = env.step(action)
    next_state = min(env.current_step, n_states-1)

    total_assets = float(env.cash) + float(env.position * future_prices[state])
    daily_results.append({
        "date": future_dates[state].strftime("%Y-%m-%d"),
        "price": float(future_prices[state]),
        "action": action_map[action],
        "reward": float(reward),
        "cash": float(env.cash),
        "position": int(env.position),
        "total_assets": total_assets
    })

    state = next_state

# --------------------------
# 6️⃣ 列印每日交易結果
# --------------------------
print("\n=== 下個月每日交易推理結果（隨機探索） ===")
print(f"初始現金: {initial_cash:.2f}\n")

for res in daily_results:
    print(f"{res['date']} | 股價: {res['price']:.2f} | 動作: {res['action']} | "
          f"當日收益: {res['reward']:.2f} | 現金: {res['cash']:.2f} | "
          f"持倉: {res['position']} | 總資產: {res['total_assets']:.2f}")

# --------------------------
# 7️⃣ 最終總結
# --------------------------
final = daily_results[-1]
print("\n=== 最終總結 ===")
print(f"最終持倉狀態: {'持股' if final['position']==1 else '空手'}")
print(f"最終現金: {final['cash']:.2f}")
print(f"最終總資產: {final['total_assets']:.2f}")

# --------------------------
# 8️⃣ 可視化每日總資產與買賣
# --------------------------
dates = [res['date'] for res in daily_results]
total_assets = [res['total_assets'] for res in daily_results]
actions = [res['action'] for res in daily_results]

plt.figure(figsize=(12,6))
plt.plot(dates, total_assets, marker='o', label='總資產')

# 標註買入與賣出
buy_days = [i for i,a in enumerate(actions) if a=='買']
sell_days = [i for i,a in enumerate(actions) if a=='賣']
plt.scatter([dates[i] for i in buy_days], [total_assets[i] for i in buy_days], color='g', marker='^', label='買入')
plt.scatter([dates[i] for i in sell_days], [total_assets[i] for i in sell_days], color='r', marker='v', label='賣出')

plt.xticks(rotation=45)
plt.ylabel('總資產')
plt.title('未來30個交易日每日交易總資產變化')
plt.legend()
plt.tight_layout()
plt.show()
