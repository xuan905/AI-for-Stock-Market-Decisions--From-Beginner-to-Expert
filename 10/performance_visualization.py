"""
檔名：performance_visualization.py
功能：可視化策略隨時間調整的收益曲線與交易信號
劇情比喻：
看 AI 隨市場動態調整策略，像分析師製作績效報告
操作結果示意：
繪製總資產曲線，標記買入與賣出信號
"""

import matplotlib.pyplot as plt
import numpy as np

# 模擬總資產
days = 30
np.random.seed(42)
total_assets = 1000*(1 + np.cumsum(np.random.normal(0.002,0.01,days)))

# 隨機生成買賣信號
buy_signals = np.random.choice([False, True], days, p=[0.8,0.2])
sell_signals = np.random.choice([False, True], days, p=[0.85,0.15])
x = np.arange(days)

plt.figure(figsize=(12,6))
plt.plot(x, total_assets, label="總資產曲線", color="blue")
plt.scatter(x[buy_signals], total_assets[buy_signals], marker="^", color="green", label="買入信號")
plt.scatter(x[sell_signals], total_assets[sell_signals], marker="v", color="red", label="賣出信號")
plt.title("自適應策略模擬總資產曲線")
plt.xlabel("交易日")
plt.ylabel("總資產")
plt.legend()
plt.grid(True)
plt.show()
