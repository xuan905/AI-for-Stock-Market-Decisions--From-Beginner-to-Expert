"""
功能：建立 LSTM 模型，預測未來股價
概念：長短期記憶網絡可捕捉長短期依賴
劇情比喻：AI 成為指揮家，根據過去節拍預測下一音符
"""

import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# 假設 X, y 已經是序列資料
X = np.random.rand(95, 5, 1)
y = np.random.rand(95,)

# 建立 LSTM 模型
model = Sequential()
model.add(LSTM(50, activation='relu', input_shape=(5,1)))
model.add(Dense(1))
model.compile(optimizer='adam', loss='mse')

model.fit(X, y, epochs=10, batch_size=16, verbose=0)

pred = model.predict(X[:5])
print("前5筆預測股價:", pred.flatten())
