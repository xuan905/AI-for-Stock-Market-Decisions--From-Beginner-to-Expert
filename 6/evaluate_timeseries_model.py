"""
功能：評估 LSTM/GRU/Temporal CNN 模型，計算 RMSE 並可視化預測股價
概念：衡量模型預測誤差，檢查預測曲線與實際股價差異
劇情比喻：李大蝦對照樂譜，檢查 AI 預測是否跟上市場節奏
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error

y_true = np.random.rand(20)
y_pred = y_true + np.random.normal(0, 0.05, size=20)

rmse = np.sqrt(mean_squared_error(y_true, y_pred))
print(f"RMSE: {rmse:.4f}")

plt.plot(y_true, label='實際股價')
plt.plot(y_pred, label='預測股價')
plt.legend()
plt.title("股價預測 vs 實際股價")
plt.show()
