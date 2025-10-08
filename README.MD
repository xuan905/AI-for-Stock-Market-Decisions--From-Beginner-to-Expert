# 專案結構說明（繁體中文）

此檔案說明專案主要目錄與檔案用途，並提供在 macOS / Windows 上建立 Python 開發環境與安裝依賴的基本步驟。

目錄概要（根目錄內以數字為子資料夾分類）：

- 1/  資料擷取與繪圖
  - fetch_stock_data.py, basic_indicator.py, kline_plot.py, plot_price_trend.py, calculate_volume.py
  - 功能：從線上（如 yfinance）抓取股價，計算基本指標、產生繪圖（matplotlib、mplfinance）。

- 2/  特徵工程與資料清理
  - clean_missing_data.py, build_feature_matrix.py, compute_technical_indicators.py, detect_outliers.py, visualize_features.py
  - 功能：處理缺值、建構 feature matrix、計算技術指標、偵測異常與特徵視覺化。

- 3/  統計分析與視覺化
  - stat_*: 描述性統計、相關性矩陣、分配圖表等（pandas、seaborn、matplotlib）。

- 4/  傳統機器學習（監督式）
  - ml_stock_*.py: 特徵工程、回歸、模型比較、train/test 切分（scikit-learn 為主）。

- 5/  分類模型與評估
  - clf_*: 標籤生成、邏輯回歸、隨機森林、XGBoost 與混淆矩陣/評估（scikit-learn、xgboost）。

- 6/  時序模型（深度學習）
  - lstm/gru/temporal CNN 與資料前處理、模型評估（tensorflow.keras 與 sklearn）。

- 7/, 7-1/, 8/, 10/, 11/, 12/  強化學習 / 多代理 / 策略評估 / 線上資料流
  - 包含環境設定（rl_env_setup_real.py）、Q-learning、policy gradient、policy optimization、模擬測試、線上資料串流、增量更新、表現可視化、多代理訓練等。
  - 重要套件：gym 或 gymnasium（環境介面）、numpy、yfinance 用於取得即時或歷史價格資料。

- 9/  因子資料準備與回測
  - factor_data_preparation.py, factor_weighting.py, strategy_backtest.py, performance_analysis.py, multi_factor_visual.py
  - 功能：準備因子、計算權重、多因子打分、回測策略與績效分析。

- 其他：
  - README.MD（專案說明）、PROJECT_STRUCTURE.md（本檔）與 requirements.txt（套件清單）。

主要依賴套件（從程式碼分析得出）：
- numpy
- pandas
- matplotlib
- seaborn
- yfinance
- mplfinance
- scikit-learn
- xgboost
- tensorflow (或 tensorflow-macos + tensorflow-metal for Apple Silicon)
- gym / gymnasium

如何在 macOS（以 zsh）建立環境與安裝套件

1) 安裝 Python
   - 建議使用官方安裝程式 (https://www.python.org/downloads/) 或使用 Homebrew：

```bash
# 安裝 Homebrew（如尚未安裝）
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
# 安裝 Python 3
brew install python
# 驗證
python3 --version
```

2) 建立虛擬環境並安裝套件

```bash
# 進入專案目錄
cd "$(dirname "$0")" || cd "/Users/jiangjinfu/Documents/python/AI for Stock Market Decisions- From Beginner to Expert"
# 建立 venv
python3 -m venv .venv
# 啟用（zsh）
source .venv/bin/activate
# 更新 pip
pip install --upgrade pip
# 安裝需求
pip install -r requirements.txt
```

3) Apple Silicon (M1/M2) 的額外建議
   - 若要使用 TensorFlow 並搭配 Apple GPU，加裝：

```bash
pip install -U pip
pip install tensorflow-macos tensorflow-metal
```

如何在 Windows 建立環境與安裝套件（PowerShell 範例）

```powershell
# 下載並安裝 Python（建議使用官方安裝程式，並勾選 Add to PATH）
# 建立虛擬環境
python -m venv .venv
# 啟用（PowerShell）
.\.venv\Scripts\Activate
# 更新 pip
pip install --upgrade pip
# 安裝需求
pip install -r requirements.txt
```

注意事項與常見問題
- TensorFlow GPU（Windows / Linux）需安裝相容的 CUDA 與 cuDNN，版本需與 TensorFlow 相容，請參考 TensorFlow 官方文件。
- 若遇到 xgboost 安裝問題，建議先嘗試 `pip install xgboost`；或在 conda env 下使用 `conda install -c conda-forge xgboost`。
- 若 yfinance 無法取到資料，請檢查網路連線與 yfinance 的 API 限制；也可改用其他資料源（例如 alpha_vantage、tushare 等）。

建議的後續工作（選項）
- 導入一個 minimal tests（例如執行 data load + calc indicator 的 smoke test）並把它加入 CI。
- 在 `requirements.txt` 加上版本號鎖定（例如使用 pip-tools 或 poetry 建立 lock 檔）。
- 撰寫快速入門範例 notebook 或 script，示範如何從資料抓取到回測一條完整 pipeline。

如需我直接幫你把 requirements 加上版本鎖定、或新增一個簡單的 smoke-test 腳本（以及執行驗證），我可以接著幫你完成。