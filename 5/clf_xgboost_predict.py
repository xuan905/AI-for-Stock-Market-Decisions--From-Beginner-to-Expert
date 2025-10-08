"""
功能：使用 XGBoost 建立高效分類模型，預測上漲機率
概念：梯度增強樹 — 不斷修正先前誤差，提升準確率
劇情比喻：AI 實驗室建立「市場雷達」，多次校正預測以更精準判斷。
"""
import xgboost as xgb
print(xgb.__version__)

import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 模擬技術指標
np.random.seed(42)
df = pd.DataFrame({
    "rsi": np.random.randn(300),
    "macd": np.random.randn(300),
    "obv": np.random.randn(300),
    "label": np.random.randint(0, 2, 300)
})

X = df[["rsi", "macd", "obv"]]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = XGBClassifier(use_label_encoder=False, eval_metric="logloss")
model.fit(X_train, y_train)

pred = model.predict(X_test)
acc = accuracy_score(y_test, pred)

print(f"🚀 XGBoost 準確率：{acc:.2f}")
