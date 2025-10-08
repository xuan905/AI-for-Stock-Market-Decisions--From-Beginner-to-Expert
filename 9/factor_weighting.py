"""
檔名：factor_weighting.py
功能：設定不同因子權重，生成綜合信號
劇情比喻：
像調配調味料，讓決策味道更平衡
"""

import pandas as pd
from factor_data_preparation import tech_factor, basic_factor, sentiment_factor

# 設定權重
weights = {'tech':0.4, 'basic':0.3, 'sentiment':0.3}

# 計算綜合因子分數
multi_factor_score = (tech_factor*weights['tech'] +
                      basic_factor*weights['basic'] +
                      sentiment_factor*weights['sentiment'])

print("=== 綜合因子分數前5筆 ===")
print(multi_factor_score.head())
