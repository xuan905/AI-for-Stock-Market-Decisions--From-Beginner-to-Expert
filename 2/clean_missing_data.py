"""
功能說明：
讀取股價資料，偵測缺失值（NaN），以「前值填補」方式處理缺漏，確保資料乾淨可用。

學習要點：
- 檢查缺失值
- 使用前值（forward fill）補值
"""

import yfinance as yf
import pandas as pd

symbol = "AAPL"
data = yf.download(symbol, start="2025-01-01", end="2025-09-30")

# 檢查缺失值
print("缺失值統計：")
print(data.isna().sum())

# 以前一筆資料補值
data = data.fillna(method="ffill")

# 再次確認
print("\n補值後缺失值統計：")
print(data.isna().sum())
