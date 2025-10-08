"""
檔名：multi_factor_visual.py
功能：可視化多因子策略每日累積收益與買賣信號
劇情比喻：
李大蝦直觀觀察每日交易決策與收益變化，像看盤高手
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------
# 1️⃣ 載入策略結果
# --------------------------
# 假設之前有策略信號與價格資料
# prices: 收盤價 pd.Series
# buy_signals / sell_signals: bool Series，True 表示當日買/賣
# 這裡示範生成假資料，可替換成實際 multi-factor 策略結果
dates = pd.date_range(start="2025-01-01", periods=60, freq="B")
prices = pd.Series(np.cumprod(1 + np.random.normal(0, 0.01, len(dates))), index=dates)

np.random.seed(42)
buy_signals = pd.Series(np.random.choice([False, True], size=len(dates), p=[0.9, 0.1]), index=dates)
sell_signals = pd.Series(np.random.choice([False, True], size=len(dates), p=[0.9, 0.1]), index=dates)

# --------------------------
# 2️⃣ 計算每日收益與累積收益
# --------------------------
# 每日收益: 今日收盤 / 昨日收盤 - 1
daily_returns = prices.pct_change().fillna(0)

# 累積收益: 以 1 為初始資產
cumulative_returns = (1 + daily_returns).cumprod()

# 確保一維 Series
if isinstance(cumulative_returns, pd.DataFrame):
    cumulative_returns = cumulative_returns.iloc[:,0]

# --------------------------
# 3️⃣ 可視化累積收益 + 買賣信號
# --------------------------
plt.figure(figsize=(14,6))
plt.plot(cumulative_returns.index, cumulative_returns.values, label="累積收益", color="blue")

# 買入信號
buy_dates = buy_signals[buy_signals].index
plt.scatter(buy_dates, cumulative_returns.loc[buy_dates], marker="^", color="green", s=100, label="買入信號")

# 賣出信號
sell_dates = sell_signals[sell_signals].index
plt.scatter(sell_dates, cumulative_returns.loc[sell_dates], marker="v", color="red", s=100, label="賣出信號")

plt.title("多因子策略每日累積收益與買賣信號")
plt.xlabel("日期")
plt.ylabel("累積收益 (以 1 為初始資產)")
plt.grid(True)
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# --------------------------
# 4️⃣ 列印每日策略簡要
# --------------------------
print("=== 前20筆交易紀錄 ===")
for date in cumulative_returns.index[:20]:
    action = "買" if buy_signals.loc[date] else ("賣" if sell_signals.loc[date] else "持有")
    print(f"{date.date()} | 收盤價: {prices.loc[date]:.2f} | 累積收益: {cumulative_returns.loc[date]:.4f} | 動作: {action}")
