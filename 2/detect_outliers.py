"""
功能說明：
利用統計方法 (Z-score) 檢測交易量的異常值，標示出明顯偏離均值的日子。

學習要點：
- 計算 Z-score
- 偵測異常交易量
"""

import yfinance as yf
import pandas as pd
import numpy as np

symbol = "AAPL"
data = yf.download(symbol, start="2025-01-01", end="2025-09-30")

# 計算 Z-score
data["Z_Volume"] = (data["Volume"] - data["Volume"].mean()) / data["Volume"].std()

# 找出異常值（>3σ）
outliers = data[data["Z_Volume"].abs() > 3]
print(outliers[["Volume", "Z_Volume"]])
