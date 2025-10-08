"""
功能：使用 GRU 模型預測股價，訓練速度快
概念：GRU 是簡化版 LSTM，仍能捕捉時間依賴
劇情比喻：簡化版指揮家，只抓主要旋律
"""

import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense

X = np.random.rand(95,5,1)
y = np.random.rand(95,)

model = Sequential()
model.add(GRU(50, activation='relu', input_shape=(5,1)))
model.add(Dense(1))
model.compile(optimizer='adam', loss='mse')

model.fit(X, y, epochs=10, batch_size=16, verbose=0)

pred = model.predict(X[:5])
print("前5筆預測股價:", pred.flatten())
