#!/usr/bin/env python3
"""
🎯 4模型对比测试 - 大秦铁路 (601006)

M1: abu (bbfamily/abu) - sklearn RandomForest回归, 技术指标特征
M2: myhhub/stock - TA_Lib形态识别, 规则信号转预测
M3: go-stock - 多因子综合评分 (情绪+技术+资金面)
M4: 我自己 - LSTM深度学习

短期: 5天每日收盘价 MAPE
长期: 20天内最高点 MAPE
"""
import warnings
warnings.filterwarnings('ignore')

import requests, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_percentage_error
import tensorflow as tf
tf.get_logger().setLevel('ERROR')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# ============================================================
# 配置
# ============================================================
STOCK_CODE = '601006'
STOCK_NAME = '大秦铁路'
TRAIN_WEEKS = 2  # 2周训练窗口
SHORT_PRED = 5   # 短期预测5天
LONG_PRED = 20   # 长期预测20天
ROLL_STEP = 1    # 滚动1周

print("=" * 70)
print(f"🎯 4模型对比测试 - {STOCK_NAME} ({STOCK_CODE})")
print("=" * 70)
print(f"   M1 abu:       sklearn RF/GBDT 机器学习回归")
print(f"   M2 myhhub:    TA_Lib 形态识别 + 规则信号")
print(f"   M3 go-stock:  多因子综合评分 (情绪+技术+资金)")
print(f"   M4 我自己:    LSTM 深度学习")
print(f"   训练窗口: {TRAIN_WEEKS}周 | 短期: {SHORT_PRED}天 | 长期: {LONG_PRED}天")
print("=" * 70)

# ============================================================
# 数据
# ============================================================
code = STOCK_CODE
kline_url = f'http://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=sh{code},day,,,600,qfq'
r = requests.get(kline_url, timeout=15)
data = r.json()['data'][f'sh{code}']['qfqday']

df_parsed = []
for row in data:
    if len(row) >= 6:
        df_parsed.append(row[:6])

df = pd.DataFrame(df_parsed, columns=['date','open','close','high','low','volume'])
for col in ['open','close','high','low','volume']:
    df[col] = df[col].astype(float)
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('date').reset_index(drop=True)

df = df[(df['date'] >= '2025-04-01') & (df['date'] <= '2025-06-30')].reset_index(drop=True)
print(f"\n📈 测试数据: {len(df)} 个交易日 ({df['date'].iloc[0].strftime('%m/%d')} ~ {df['date'].iloc[-1].strftime('%m/%d')})")

# ============================================================
# 工具
# ============================================================
def mape(true, pred):
    return np.mean(np.abs((true - pred) / true)) * 100

def mape_single(true, pred):
    return abs(true - pred) / true * 100

def safe_convert(obj):
    if isinstance(obj, (np.integer, np.int64)): return int(obj)
    if isinstance(obj, (np.floating, np.float32, np.float64)): return float(obj)
    if isinstance(obj, np.ndarray): return obj.tolist()
    if isinstance(obj, list): return [safe_convert(i) for i in obj]
    if isinstance(obj, dict): return {k: safe_convert(v) for k, v in obj.items()}
    return obj

# ============================================================
# M1: abu 思路 - sklearn RandomForest + GradientBoosting 回归
# 特征: 技术指标 (MA, RSI, MACD, Bollinger, ATR, 成交量)
# 训练: 前N天数据 → 预测下一天收盘价
# ============================================================
def m1_abu_build(train_df, pred_days):
    """abu MLBu: 机器学习回归预测"""
    d = train_df.copy()
    # 技术指标特征 (类似 abu MLBu 的特征工程)
    d['ma5'] = d['close'].rolling(5).mean()
    d['ma10'] = d['close'].rolling(10).mean()
    d['ma20'] = d['close'].rolling(20).mean() if len(d) >= 20 else d['close'].rolling(10).mean()
    d['pct_chg'] = d['close'].pct_change()
    d['vol_ratio'] = d['volume'] / d['volume'].rolling(5).mean()
    d['amplitude'] = (d['high'] - d['low']) / d['close']
    d['upper_band'] = d['close'].rolling(20).mean() + 2 * d['close'].rolling(20).std() if len(d) >= 20 else d['close'].rolling(10).mean() + 2 * d['close'].rolling(10).std()
    d['lower_band'] = d['close'].rolling(20).mean() - 2 * d['close'].rolling(20).std() if len(d) >= 20 else d['close'].rolling(10).mean() - 2 * d['close'].rolling(10).std()
    d['band_width'] = (d['upper_band'] - d['lower_band']) / d['close'].rolling(20).mean() if len(d) >= 20 else (d['upper_band'] - d['lower_band']) / d['close'].rolling(10).mean()
    # RSI
    delta = d['close'].diff()
    gain = delta.clip(lower=0).rolling(6).mean()
    loss = (-delta.clip(upper=0)).rolling(6).mean()
    rs = gain / loss.replace(0, np.nan)
    d['rsi'] = 100 - 100 / (1 + rs)
    # 成交量变化
    d['vol_chg'] = d['volume'].pct_change()

    cols = ['open','close','high','low','volume','ma5','pct_chg','vol_ratio','amplitude','rsi','vol_chg']
    cols = ['open','close','high','low','volume','ma5','pct_chg','vol_ratio','amplitude']
    extra = ['ma10','ma20','upper_band','lower_band','band_width','rsi','vol_chg']
    for c in extra:
        if c in d.columns:
            # 只要这一列有至少1个有效值就加入
            non_null = d[c].dropna()
            if len(non_null) >= 2:
                cols.append(c)

    feat = d[cols].dropna()
    target = d['close'].shift(-1).dropna()
    feat = feat.iloc[:len(target)]
    target = target.iloc[:len(feat)]

    if len(feat) < 2:
        # 回退: 只用最基础的列
        base_cols = ['close']
        if 'ma5' in d.columns and d['ma5'].notna().any():
            base_cols.append('ma5')
        feat2 = d[base_cols].dropna()
        target2 = d['close'].shift(-1).dropna()
        feat2 = feat2.iloc[:len(target2)]
        target2 = target2.iloc[:len(feat2)]
        feat, target = feat2, target2

    if len(feat) < 2:
        return None, None

    rf = RandomForestRegressor(n_estimators=200, max_depth=6, random_state=42, n_jobs=-1)
    gb = GradientBoostingRegressor(n_estimators=100, max_depth=4, random_state=42)
    rf.fit(feat, target)
    gb.fit(feat, target)

    # 预测
    last_row = feat.iloc[-1:].copy()
    predictions = []
    current_price = d['close'].iloc[-1]
    for _ in range(pred_days):
        pred_rf = rf.predict(last_row)[0]
        pred_gb = gb.predict(last_row)[0]
        pred = 0.6 * pred_rf + 0.4 * pred_gb
        predictions.append(pred)
        last_row = last_row.copy()
        last_row['close'] = pred
        last_row['pct_chg'] = (pred / last_row['close'].iloc[0] - 1) if last_row['close'].iloc[0] != 0 else 0
        last_row['amplitude'] = last_row['amplitude'] * 0.5
        last_row['ma5'] = pred
        last_row['vol_ratio'] = last_row['vol_ratio'] * 0.8

    pred_arr = np.array(predictions)

    if pred_days > 5:
        pred_short = predictions[:5]
        short_trend = (pred_short[-1] - pred_short[0]) / pred_short[0] if pred_short[0] > 0 else 0
        # 从训练数据直接取高
        hist_high = float(train_df['high'].max()) if 'high' in train_df.columns else float(train_df['close'].max())
        estimated_high = max(np.max(pred_short), hist_high * (1 + max(short_trend, 0) * 0.15))
        # 长期数组
        long_preds = np.zeros(pred_days)
        long_preds[:5] = pred_short
        for i in range(5, pred_days):
            long_preds[i] = estimated_high * (0.98 + 0.02 * np.sin(i * 0.3))
        return long_preds, (rf, gb)

    return pred_arr, (rf, gb)

# ============================================================
# M2: myhhub 思路 - TA_Lib 形态识别 + 规则信号
# 不直接预测价格，而是判断"突破/趋势"信号，
# 将信号转换为价格预测：
#   - 突破信号: 预测目标价格 = 当前价 + 突破幅度
#   - 持续信号: 预测 = 当前价 * 趋势延续比例
#   - 无信号: 预测 = 当前价 (横盘)
# ============================================================
def m2_myhhub_build(train_df, pred_days):
    """myhhub/stock: 形态识别转价格预测"""
    d = train_df.copy()

    # 计算均线 (TA_Lib风格)
    d['ma5'] = d['close'].rolling(5).mean()
    d['ma10'] = d['close'].rolling(10).mean() if len(d) >= 10 else d['close'].rolling(5).mean()
    d['ma20'] = d['close'].rolling(20).mean() if len(d) >= 20 else d['close'].rolling(10).mean()

    last_close = d['close'].iloc[-1]
    last_ma5 = d['ma5'].iloc[-1]
    last_ma10 = d['ma10'].iloc[-1] if 'ma10' in d.columns else d['ma5'].iloc[-1]
    last_ma20 = d['ma20'].iloc[-1] if 'ma20' in d.columns else d['ma5'].iloc[-1]

    predictions = []
    current_price = last_close

    for day in range(pred_days):
        # --- 形态识别逻辑 (从myhhub策略提炼) ---

        # 规则1: 均线多头 (keep_increasing)
        ma_up = (last_ma5 > last_ma10 > last_ma20)
        # 规则2: 收盘价站上5日均线 (突破)
        breakout = (last_close > last_ma5)
        # 规则3: 突破平台 (突破前高)
        recent_high = d['high'].tail(5).max() if day == 0 else predictions[-1] if predictions else last_close
        platform_break = (last_close > recent_high) if day == 0 else (current_price > recent_high)

        # 规则4: 成交量配合
        recent_vol = d['volume'].tail(5).mean() if day == 0 else d['volume'].iloc[-1]
        avg_vol = d['volume'].mean()
        volume_support = (recent_vol > avg_vol * 1.2) if day == 0 else True

        # 综合信号判断
        if ma_up and breakout and (platform_break or volume_support):
            # 强势突破: 预测上涨
            predicted = current_price * 1.02  # 预期2%涨幅
            signal = 'BREAKOUT_BULL'
        elif breakout and last_close > last_ma5:
            # 站上均线: 小幅上涨
            predicted = current_price * 1.005
            signal = 'MA_SUPPORT'
        elif last_close < last_ma5 < last_ma10:
            # 空头排列: 下跌
            predicted = current_price * 0.995
            signal = 'BEARISH'
        elif not ma_up and breakout:
            # 弱势突破: 震荡
            predicted = current_price * 1.002
            signal = 'WEAK_BREAKOUT'
        else:
            # 无明确信号: 横盘
            predicted = current_price
            signal = 'SIDEWAYS'

        # 衰减预测幅度 (离训练数据越远越不确信)
        decay = 1.0 - 0.1 * day  # 每天衰减10%的信心
        base_return = (predicted / current_price - 1)
        predicted = current_price * (1 + base_return * decay)

        predictions.append(predicted)
        current_price = predicted

    return np.array(predictions)

# ============================================================
# M3: go-stock 思路 - 多因子综合评分
# 情绪面 (基于近期走势): 强势+1分, 弱势-1分
# 技术面 (MA/RSI/成交量): 综合打分
# 资金面 (放量/缩量): 打分
# 最终评分 → 价格预测映射
# ============================================================
def m3_gostock_build(train_df, pred_days):
    """go-stock: 多因子综合评分预测"""
    d = train_df.copy()

    # 技术面指标
    d['ma5'] = d['close'].rolling(5).mean()
    d['ma10'] = d['close'].rolling(10).mean() if len(d) >= 10 else d['close'].rolling(5).mean()
    d['rsi'] = None
    if len(d) >= 6:
        delta = d['close'].diff()
        gain = delta.clip(lower=0).rolling(6).mean()
        loss = (-delta.clip(upper=0)).rolling(6).mean()
        rs = gain / loss.replace(0, np.nan)
        d['rsi'] = 100 - 100 / (1 + rs)

    last_close = d['close'].iloc[-1]

    def calc_score(price_df, index):
        """计算单日内各因子评分, 返回综合得分"""
        score = 0.0

        # --- 情绪面 (基于近期5日走势) ---
        if len(price_df) >= 5:
            recent_returns = price_df['close'].iloc[-5:].pct_change().dropna()
            if recent_returns.mean() > 0.01:
                score += 1  # 强势情绪
            elif recent_returns.mean() < -0.01:
                score -= 1  # 弱势情绪

        # --- 技术面 ---
        # MA多头
        if 'ma5' in price_df.columns and 'ma10' in price_df.columns:
            ma5 = price_df['ma5'].iloc[index]
            ma10 = price_df['ma10'].iloc[index]
            if ma5 > ma10 and price_df['close'].iloc[index] > ma5:
                score += 1.5  # 均线多头
            elif ma5 < ma10:
                score -= 1    # 均线空头
            elif price_df['close'].iloc[index] > ma5:
                score += 0.5  # 站上均线

        # RSI
        if 'rsi' in price_df.columns and price_df['rsi'].iloc[index] is not None:
            rsi_val = price_df['rsi'].iloc[index]
            if not np.isnan(rsi_val):
                if rsi_val > 70:
                    score -= 0.5  # 超买
                elif rsi_val < 30:
                    score += 0.5  # 超卖
                elif rsi_val > 50:
                    score += 0.5  # 强势区

        # --- 资金面 ---
        if 'volume' in price_df.columns and len(price_df) >= 5:
            recent_vol = price_df['volume'].iloc[-5:].mean()
            avg_vol = price_df['volume'].mean()
            if recent_vol > avg_vol * 1.5:
                score += 1  # 放量
            elif recent_vol < avg_vol * 0.5:
                score -= 0.5  # 缩量

        return score

    predictions = []
    current_df = d.copy()

    for day in range(pred_days):
        idx = len(current_df) - 1
        total_score = calc_score(current_df, idx)

        # 评分映射到价格变动 (基于go-stock的多因子加权)
        # 总分范围约 -3 ~ +3
        # 映射: score → 日涨跌幅
        # 1分 ≈ 0.3%预期涨幅
        expected_return = total_score * 0.003  # 每分0.3%

        # 衰减
        decay = 1.0 - 0.15 * day
        expected_return *= decay

        predicted = current_df['close'].iloc[-1] * (1 + expected_return)
        predictions.append(predicted)

        # 更新数据用于下一天预测
        new_row = {'date': current_df['date'].iloc[-1], 'open': predicted, 'close': predicted,
                   'high': predicted * 1.01, 'low': predicted * 0.99, 'volume': current_df['volume'].iloc[-1] * 0.8}
        current_df = pd.concat([current_df, pd.DataFrame([new_row])], ignore_index=True)
        # 重新计算指标
        current_df['ma5'] = current_df['close'].rolling(5).mean()
        if len(current_df) >= 10:
            current_df['ma10'] = current_df['close'].rolling(10).mean()
        if 'rsi' in current_df.columns:
            delta = current_df['close'].diff()
            gain = delta.clip(lower=0).rolling(6).mean()
            loss = (-delta.clip(upper=0)).rolling(6).mean()
            rs = gain / loss.replace(0, np.nan)
            current_df['rsi'] = 100 - 100 / (1 + rs)

    return np.array(predictions)

# ============================================================
# M4: 我自己 - LSTM深度学习
# ============================================================
def m4_mine_build(train_close, pred_days, window=8):
    """我自己: LSTM 深度学习"""
    tf.random.set_seed(42)
    window = min(window, max(3, len(train_close) - 2))
    if len(train_close) < window + 2:
        raise ValueError("Insufficient data")

    scaler = MinMaxScaler(feature_range=(0, 1))
    train_scaled = scaler.fit_transform(train_close.reshape(-1, 1))

    X, Y = [], []
    for i in range(len(train_scaled) - window):
        X.append(train_scaled[i:i+window])
        Y.append(train_scaled[i+window])
    X, Y = np.array(X), np.array(Y)
    if len(X) == 0:
        raise ValueError("No training samples")

    model = tf.keras.Sequential([
        tf.keras.layers.LSTM(64, input_shape=(window, 1), return_sequences=True),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.LSTM(32, return_sequences=False),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(16, activation='relu'),
        tf.keras.layers.Dense(1)
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss='mse')
    model.fit(X, Y, epochs=150, batch_size=max(2, len(X)//2), verbose=0,
              callbacks=[tf.keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True)])

    last_window = train_scaled[-window:]
    preds = []
    for _ in range(pred_days):
        pred = model.predict(last_window.reshape(1, window, 1), verbose=0)[0][0]
        preds.append(pred)
        last_window = np.roll(last_window, shift=-1)
        last_window[-1] = pred
        last_window = last_window.reshape(window, 1)

    return scaler.inverse_transform(np.array(preds).reshape(-1, 1)).flatten()

# ============================================================
# 滚动测试
# ============================================================
print(f"\n{'=' * 70}")
print("🔄 开始4模型滚动测试...")
print("=" * 70)

train_window = TRAIN_WEEKS * 5
roll_days = ROLL_STEP * 5
total_days = len(df)
end_idx = total_days - LONG_PRED

results_log = []
step = 0
start_idx = 0

while start_idx + train_window < end_idx:
    step += 1

    train_end = start_idx + train_window
    short_end = train_end + SHORT_PRED
    long_end = train_end + LONG_PRED

    if long_end > total_days:
        break

    train_data = df.iloc[start_idx:train_end].copy()
    short_true = df.iloc[train_end:short_end]['close'].values
    long_data = df.iloc[train_end:long_end]
    long_true_high = long_data['high'].max()
    train_close = train_data['close'].values

    # --- 短期预测 ---
    preds = {}
    mapes = {}

    # M1 abu
    try:
        p1, _ = m1_abu_build(train_data, SHORT_PRED)
        if p1 is not None and len(p1) == len(short_true):
            preds['M1'] = p1
            mapes['M1'] = mape(short_true, p1)
        else:
            mapes['M1'] = 999
    except Exception as e:
        mapes['M1'] = 999

    # M2 myhhub
    try:
        p2 = m2_myhhub_build(train_data, SHORT_PRED)
        if p2 is not None and len(p2) == len(short_true):
            preds['M2'] = p2
            mapes['M2'] = mape(short_true, p2)
        else:
            mapes['M2'] = 999
    except Exception as e:
        mapes['M2'] = 999

    # M3 go-stock
    try:
        p3 = m3_gostock_build(train_data, SHORT_PRED)
        if p3 is not None and len(p3) == len(short_true):
            preds['M3'] = p3
            mapes['M3'] = mape(short_true, p3)
        else:
            mapes['M3'] = 999
    except Exception as e:
        mapes['M3'] = 999

    # M4 mine
    try:
        p4 = m4_mine_build(train_close, SHORT_PRED)
        if p4 is not None and len(p4) == len(short_true):
            preds['M4'] = p4
            mapes['M4'] = mape(short_true, p4)
        else:
            mapes['M4'] = 999
    except Exception as e:
        mapes['M4'] = 999

    # --- 长期预测 (最高点) ---
    long_preds = {}
    long_mapes = {}

    for mid, pfunc, use_df in [('M2', m2_myhhub_build, train_data),
                                 ('M3', m3_gostock_build, train_data)]:
        try:
            lp = pfunc(use_df, LONG_PRED)
            if lp is not None and len(lp) == LONG_PRED:
                long_preds[mid] = np.max(lp)
                long_mapes[mid] = mape_single(long_true_high, np.max(lp))
            else:
                long_mapes[mid] = 999
        except Exception as e:
            long_mapes[mid] = 999

    # M1 abu 返回 (predictions, models) 元组
    try:
        lp1, _ = m1_abu_build(train_data, LONG_PRED)
        if lp1 is not None and len(lp1) == LONG_PRED:
            long_preds['M1'] = np.max(lp1)
            long_mapes['M1'] = mape_single(long_true_high, np.max(lp1))
        else:
            long_mapes['M1'] = 999
    except Exception as e:
        long_mapes['M1'] = 999

    try:
        lp4 = m4_mine_build(train_close, LONG_PRED)
        if lp4 is not None and len(lp4) == LONG_PRED:
            long_preds['M4'] = np.max(lp4)
            long_mapes['M4'] = mape_single(long_true_high, np.max(lp4))
        else:
            long_mapes['M4'] = 999
    except Exception as e:
        long_mapes['M4'] = 999

    # 记录
    log_entry = {
        'step': step,
        'train_period': f"{train_data['date'].iloc[0].strftime('%m/%d')}~{train_data['date'].iloc[-1].strftime('%m/%d')}",
        'short_dates': df.iloc[train_end:short_end]['date'].dt.strftime('%m-%d').tolist(),
        'true_short': short_true.tolist(),
        'true_high': long_true_high,
    }
    for mid in ['M1', 'M2', 'M3', 'M4']:
        log_entry[f'{mid}_short_mape'] = float(mapes.get(mid, 999))
        log_entry[f'{mid}_long_mape'] = float(long_mapes.get(mid, 999))
        log_entry[f'{mid}_high_pred'] = float(long_preds.get(mid, 0))

    results_log.append(log_entry)

    # 打印
    print(f"\nStep {step}: 训练{log_entry['train_period']} → 预测{df.iloc[train_end:short_end]['date'].dt.strftime('%m-%d').tolist()}")
    print(f"  短期MAPE: M1={mapes['M1']:.1f}% M2={mapes['M2']:.1f}% M3={mapes['M3']:.1f}% M4={mapes['M4']:.1f}%")
    print(f"  长期MAPE: M1={long_mapes['M1']:.1f}% M2={long_mapes['M2']:.1f}% M3={long_mapes['M3']:.1f}% M4={long_mapes['M4']:.1f}% | 真实高:{long_true_high:.2f}")
    for mid in ['M1', 'M2', 'M3', 'M4']:
        print(f"    {mid}预测高:{long_preds.get(mid, 0):.2f}")

    start_idx += roll_days

print(f"\n{'=' * 70}")
print(f"✅ 测试完成，共 {step} 步")
print("=" * 70)

# ============================================================
# 汇总
# ============================================================
def collect(logs, key):
    return [l[key] for l in logs if l[key] < 999]

def stats(vals):
    return {'n': len(vals), 'avg': np.mean(vals) if vals else 999,
            'min': np.min(vals) if vals else 999, 'max': np.max(vals) if vals else 999}

s1s = stats(collect(results_log, 'M1_short_mape'))
s2s = stats(collect(results_log, 'M2_short_mape'))
s3s = stats(collect(results_log, 'M3_short_mape'))
s4s = stats(collect(results_log, 'M4_short_mape'))

l1s = stats(collect(results_log, 'M1_long_mape'))
l2s = stats(collect(results_log, 'M2_long_mape'))
l3s = stats(collect(results_log, 'M3_long_mape'))
l4s = stats(collect(results_log, 'M4_long_mape'))

print(f"\n{'=' * 70}")
print("📊 短期预测 (5天每日收盘价 MAPE)")
print("=" * 70)
header = f"{'指标':<12} {'M1 abu ML':>12} {'M2 myhhub规则':>14} {'M3 go-stock评分':>16} {'M4 我LSTM':>12}"
print(header)
print("-" * 70)
print(f"{'有效步数':<12} {s1s['n']:>12} {s2s['n']:>14} {s3s['n']:>16} {s4s['n']:>12}")
print("-" * 70)
print(f"{'平均MAPE':<12} {s1s['avg']:>11.2f}% {s2s['avg']:>13.2f}% {s3s['avg']:>15.2f}% {s4s['avg']:>11.2f}%")
print(f"{'最小MAPE':<12} {s1s['min']:>11.2f}% {s2s['min']:>13.2f}% {s3s['min']:>15.2f}% {s4s['min']:>11.2f}%")
print(f"{'最大MAPE':<12} {s1s['max']:>11.2f}% {s2s['max']:>13.2f}% {s3s['max']:>15.2f}% {s4s['max']:>11.2f}%")

print(f"\n{'=' * 70}")
print("📊 长期预测 (月内最高点 MAPE)")
print("=" * 70)
print(header)
print("-" * 70)
print(f"{'有效步数':<12} {l1s['n']:>12} {l2s['n']:>14} {l3s['n']:>16} {l4s['n']:>12}")
print("-" * 70)
print(f"{'平均MAPE':<12} {l1s['avg']:>11.2f}% {l2s['avg']:>13.2f}% {l3s['avg']:>15.2f}% {l4s['avg']:>11.2f}%")
print(f"{'最小MAPE':<12} {l1s['min']:>11.2f}% {l2s['min']:>13.2f}% {l3s['min']:>15.2f}% {l4s['min']:>11.2f}%")
print(f"{'最大MAPE':<12} {l1s['max']:>11.2f}% {l2s['max']:>13.2f}% {l3s['max']:>15.2f}% {l4s['max']:>11.2f}%")

# ============================================================
# 综合评分
# ============================================================
def score(avg):
    return max(0, 100 - avg * 15) if avg < 999 else 0

short_scores = {'M1': score(s1s['avg']), 'M2': score(s2s['avg']),
                'M3': score(s3s['avg']), 'M4': score(s4s['avg'])}
long_scores = {'M1': score(l1s['avg']), 'M2': score(l2s['avg']),
               'M3': score(l3s['avg']), 'M4': score(l4s['avg'])}
composites = {m: (short_scores[m] + long_scores[m]) / 2 for m in ['M1', 'M2', 'M3', 'M4']}

print(f"\n{'=' * 70}")
print("📊 综合评分 (短期50% + 长期50%)")
print("=" * 70)
print(f"{'模型':<25} {'短期分':>8} {'长期分':>8} {'综合':>8}  {'排名'}")
print("-" * 60)
names = {'M1': 'abu ML回归', 'M2': 'myhhub形态', 'M3': 'go-stock评分', 'M4': '我LSTM'}
for mid in ['M1', 'M2', 'M3', 'M4']:
    print(f"{mid+' '+names[mid]:<25} {short_scores[mid]:>7.1f} {long_scores[mid]:>7.1f} {composites[mid]:>7.1f}")

ranking = sorted(composites.items(), key=lambda x: x[1], reverse=True)
print("-" * 60)
medals = ['🥇','🥈','🥉','4️⃣']
for i, (mid, sc) in enumerate(ranking, 1):
    print(f"   {medals[i-1]} {mid} {names[mid]}: {sc:.1f}分")

print(f"\n🏆 最佳模型: {ranking[0][0]} {names[ranking[0][0]]} ({ranking[0][1]:.1f}分)")

# ============================================================
# 可视化
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
plt.rcParams['font.sans-serif'] = ['Arial']
colors = ['#2196F3', '#FF5722', '#4CAF50', '#9C27B0']
models = ['M1 abu ML', 'M2 myhhub规则', 'M3 go-stock评分', 'M4 我LSTM']

# 图1: 短期MAPE
ax1 = axes[0][0]
s_avgs = [s1s['avg'], s2s['avg'], s3s['avg'], s4s['avg']]
bars = ax1.bar(models, s_avgs, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
for bar, val in zip(bars, s_avgs):
    ax1.text(bar.get_x()+bar.get_width()/2., bar.get_height()+0.05, f'{val:.2f}%',
             ha='center', va='bottom', fontsize=11, fontweight='bold')
ax1.set_title('短期预测 - 5天MAPE', fontsize=13)
ax1.set_ylabel('MAPE (%)')
ax1.grid(True, alpha=0.3, axis='y')

# 图2: 长期MAPE
ax2 = axes[0][1]
l_avgs = [l1s['avg'], l2s['avg'], l3s['avg'], l4s['avg']]
bars = ax2.bar(models, l_avgs, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
for bar, val in zip(bars, l_avgs):
    ax2.text(bar.get_x()+bar.get_width()/2., bar.get_height()+0.05, f'{val:.2f}%',
             ha='center', va='bottom', fontsize=11, fontweight='bold')
ax2.set_title('长期预测 - 最高点MAPE', fontsize=13)
ax2.set_ylabel('MAPE (%)')
ax2.grid(True, alpha=0.3, axis='y')

# 图3: 每步短期
ax3 = axes[1][0]
steps = len(results_log)
x = np.arange(steps)
width = 0.2
for i, mid in enumerate(['M1','M2','M3','M4']):
    ax3.bar(x+(i-1.5)*width, [l[f'{mid}_short_mape'] for l in results_log], width, color=colors[i], label=mid, alpha=0.8)
ax3.set_title('每步短期MAPE', fontsize=13)
ax3.set_ylabel('MAPE (%)')
ax3.set_xticks(x)
ax3.set_xticklabels([f'S{l["step"]}' for l in results_log], fontsize=8)
ax3.legend(fontsize=8)
ax3.grid(True, alpha=0.3)

# 图4: 每步长期
ax4 = axes[1][1]
for i, mid in enumerate(['M1','M2','M3','M4']):
    ax4.bar(x+(i-1.5)*width, [l[f'{mid}_long_mape'] for l in results_log], width, color=colors[i], label=mid, alpha=0.8)
ax4.set_title('每步长期MAPE (最高点)', fontsize=13)
ax4.set_ylabel('MAPE (%)')
ax4.set_xticks(x)
ax4.set_xticklabels([f'S{l["step"]}' for l in results_log], fontsize=8)
ax4.legend(fontsize=8)
ax4.grid(True, alpha=0.3)

plt.tight_layout()
output_path = '/Users/frank/4_models_final.png'
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print(f"\n📈 图表已保存: {output_path}")

# 保存数据
detail = {
    'config': {
        'stock': f'{STOCK_NAME} ({STOCK_CODE})',
        'models': {
            'M1': 'abu (bbfamily/abu) - sklearn RF+GBDT机器学习回归',
            'M2': 'myhhub/stock - TA_Lib形态识别规则信号',
            'M3': 'go-stock - 多因子综合评分',
            'M4': '我自己 - LSTM深度学习',
        },
        'test_period': f'{df["date"].iloc[0].strftime("%Y-%m-%d")} ~ {df["date"].iloc[-1].strftime("%Y-%m-%d")}',
        'total_steps': step,
    },
    'results': safe_convert(results_log),
    'summary': {
        'short_term': {'M1': safe_convert(s1s), 'M2': safe_convert(s2s),
                       'M3': safe_convert(s3s), 'M4': safe_convert(s4s)},
        'long_term': {'M1': safe_convert(l1s), 'M2': safe_convert(l2s),
                      'M3': safe_convert(l3s), 'M4': safe_convert(l4s)},
        'scores': safe_convert({'short': short_scores, 'long': long_scores, 'composite': composites}),
        'ranking': [(m, float(s)) for m, s in ranking],
    },
}
with open('/Users/frank/4_models_final_detail.json', 'w', encoding='utf-8') as f:
    json.dump(detail, f, ensure_ascii=False, indent=2)
print(f"📊 详细数据: /Users/frank/4_models_final_detail.json")

print(f"\n{'=' * 70}")
print("✅ 4模型对比测试全部完成!")
print("=" * 70)