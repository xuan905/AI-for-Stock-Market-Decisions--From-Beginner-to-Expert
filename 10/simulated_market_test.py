"""
檔名：simulated_market_test.py
功能：模擬不同市場環境下策略表現，觀察收益與風險
劇情比喻：
在牛市、熊市與震盪市模擬，像交易員演練各種行情應對
操作結果示意：
列印累積收益、每日收益
"""

import numpy as np
import pandas as pd

# 模擬三種市場：牛市、熊市、震盪市
np.random.seed(42)
market_types = ["Bull", "Bear", "Sideways"]
length = 30

for m in market_types:
    if m=="Bull":
        returns = np.random.normal(0.01,0.02,length)
    elif m=="Bear":
        returns = np.random.normal(-0.01,0.02,length)
    else:
        returns = np.random.normal(0.0,0.01,length)
    
    cum_returns = (1 + pd.Series(returns)).cumprod() -1
    print(f"\n=== {m} 市場模擬 ===")
    for i,r in enumerate(returns):
        print(f"Day {i+1}: 當日收益 {r:.4f} | 累積收益 {cum_returns[i]:.4f}")
