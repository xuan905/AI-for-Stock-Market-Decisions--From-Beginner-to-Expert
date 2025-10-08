"""
檔名：strategy_convergence.py
功能：分析策略收斂與穩定性
劇情比喻：
評估群體行為，觀察是否出現穩定交易策略，如都市交易員群體智慧
操作示意：
輸出每個 Agent 的平均 Q 值，以觀察策略是否收斂
"""
import numpy as np
from marl_training import q_tables

for i, qt in enumerate(q_tables):
    mean_q = np.mean(qt)
    print(f"Agent {i} 平均 Q 值: {mean_q:.4f}")
print("策略收斂性初步觀察完成")
