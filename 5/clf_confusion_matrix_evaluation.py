"""
功能：繪製混淆矩陣比較不同模型結果
概念：模型評估與誤差分析
劇情比喻：李大蝦檢討預測報告，檢視每次誤判的原因。
"""

import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

np.random.seed(42)
df = pd.DataFrame({
    "feature1": np.random.randn(150),
    "feature2": np.random.randn(150),
    "feature3": np.random.randn(150),
    "label": np.random.randint(0, 2, 150)
})

X = df[["feature1", "feature2", "feature3"]]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    "Logistic": LogisticRegression(),
    "RandomForest": RandomForestClassifier(random_state=42)
}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"📊 {name} 模型準確率：{acc:.2f}")

    cm = confusion_matrix(y_test, y_pred)
    ConfusionMatrixDisplay(cm).plot()
    plt.title(f"{name} 混淆矩陣")
    plt.show()
