"""
檔名：performance_analysis.py
功能：分析策略收益、波動與最大回撤
劇情比喻：
評估策略表現，如都市分析師做績效報告
"""

import pandas as pd
import numpy as np
from strategy_backtest import cumulative_returns

# 日報酬率
daily_returns = cumulative_returns.pct_change().fillna(0)

# 假設 cumulative_returns 是 DataFrame，先取單一欄位：
if isinstance(cumulative_returns, pd.DataFrame):
    cumulative_returns = cumulative_returns.iloc[:,0]

# 計算每日報酬
daily_returns = cumulative_returns.pct_change(fill_method=None).fillna(0)

# 強制轉 float
mean_return = float(daily_returns.mean())
volatility = float(daily_returns.std())
max_drawdown = float((cumulative_returns / cumulative_returns.cummax() - 1).min())

print("=== 策略績效分析 ===")
print(f"平均每日收益: {mean_return:.4f}")
print(f"波動率: {volatility:.4f}")
print(f"最大回撤: {max_drawdown:.4f}")
