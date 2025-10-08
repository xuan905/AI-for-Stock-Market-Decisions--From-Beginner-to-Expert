"""
檔名：stop_loss_take_profit.py
功能：模擬止損止盈策略
劇情比喻：
給交易加上安全繩，跌太多自動賣出
"""

import numpy as np
import yfinance as yf
from rl_env_setup_real import RealStockEnv

data = yf.download("AAPL", period="3mo", interval="1d")
prices = data['Close'].values

env = RealStockEnv(prices, initial_cash=1000.0)
stop_loss_pct = 0.03  # 最大虧損 3%
take_profit_pct = 0.05  # 最大盈利 5%

obs, _ = env.reset()
state = env.current_step
done = False

while not done:
    # 簡單策略: 若持股且跌幅超過 stop_loss，賣出
    if env.position == 1:
        entry_price = env.entry_price
        change = (prices[state] - entry_price)/entry_price
        if change <= -stop_loss_pct:
            action = 0  # 賣
        elif change >= take_profit_pct:
            action = 0  # 賣
        else:
            action = 1  # 持有
    else:
        action = 2  # 買入

    next_obs, reward, done, _, _ = env.step(action)
    state = min(env.current_step, len(prices)-1)
    print(f"{state} | 股價: {prices[state]:.2f} | 動作: {['賣','持有','買'][action]} | 當日收益: {reward:.2f}")
