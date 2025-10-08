"""
檔名：adaptive_signal_generator.py
功能：動態生成買賣信號，基於最近漲幅和持倉狀態調整
劇情比喻：
根據當前市場情況，自動調整進出場信號，如交易員靈活調整投資比例
操作結果示意：
列印每日股價、信號與動作
"""

import yfinance as yf
from rl_env_setup_real import RealStockEnv
import numpy as np

data = yf.download("AAPL", period="3mo", interval="1d")
prices = data['Close'].squeeze()

env = RealStockEnv(prices, initial_cash=1000)
n_states = len(prices)
action_map = {0:"賣",1:"持有",2:"買"}

obs, _ = env.reset()
state = env.current_step
done = False

while not done:
    # 漲幅訊號
    pct_change = (prices[state] - prices[state-1])/prices[state-1] if state>0 else 0
    action = 1  # 預設持有
    
    # 自適應信號
    if pct_change > 0.01 and env.position==0:
        action = 2  # 買
    elif pct_change < -0.01 and env.position==1:
        action = 0  # 賣
    
    next_obs, reward, done, _, _ = env.step(action)
    
    print(f"{state} | 收盤: {prices[state]:.2f} | 漲幅: {pct_change:.4f} | 信號: {action_map[action]}")
    state = min(env.current_step, n_states-1)
