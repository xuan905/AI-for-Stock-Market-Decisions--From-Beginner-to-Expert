"""
功能：使用 Temporal CNN 提取時間序列局部特徵並預測股價
概念：卷積層可捕捉局部波動模式
劇情比喻：AI 聚焦股價局部波動，就像解析樂譜局部節奏
"""

import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, Dense, Flatten

X = np.random.rand(95,5,1)
y = np.random.rand(95,)

model = Sequential()
model.add(Conv1D(filters=32, kernel_size=2, activation='relu', input_shape=(5,1)))
model.add(Flatten())
model.add(Dense(1))
model.compile(optimizer='adam', loss='mse')

model.fit(X, y, epochs=10, batch_size=16, verbose=0)

pred = model.predict(X[:5])
print("前5筆預測股價:", pred.flatten())
