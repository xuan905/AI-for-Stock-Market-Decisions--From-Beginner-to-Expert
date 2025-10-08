"""
檔名：strategy_backtest.py
功能：回測綜合因子策略效果
劇情比喻：
模擬歷史交易，驗證策略穩健性
"""

import pandas as pd
from factor_weighting import multi_factor_score
import yfinance as yf

data = yf.download("AAPL", period="6mo", interval="1d")
prices = data['Close']

# 簡單策略：score>0.5 -> 買，<0.5 -> 賣
positions = (multi_factor_score > 0.5).astype(int)

# 計算每日報酬
returns = prices.pct_change().fillna(0)
strategy_returns = positions.shift(1) * returns

# 累積收益
cumulative_returns = (1 + strategy_returns).cumprod()

print("=== 策略累積收益前5筆 ===")
print(cumulative_returns.head())
