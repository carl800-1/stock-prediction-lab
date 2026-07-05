#!/usr/bin/env python3
"""
大秦铁路 (601006) 股票分析与预测
数据来源: 腾讯财经 (实时行情 + 前复权日K)
模型: LSTM (tf.keras)
"""
import warnings
warnings.filterwarnings('ignore')

import requests
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from stockstats import StockDataFrame

# ============================================================
# 1. 数据采集
# ============================================================
print("=" * 60)
print("📊 大秦铁路 (601006) 股票分析与预测")
print("=" * 60)

# 1.1 实时行情
code = "601006"
realtime_url = f"https://qt.gtimg.cn/q=sh{code}"
r = requests.get(realtime_url, timeout=15)
realtime_raw = r.text

# 解析腾讯行情: 去掉 v_sh601006=" 前缀
data_str = realtime_raw.split('="')[1]
fields = data_str.split('~')
name = fields[1]
current_price = float(fields[3])
yesterday_close = float(fields[4])
open_price = float(fields[5])
volume = int(float(fields[6]))
amount = int(float(fields[7]))
change = current_price - yesterday_close
change_pct = (change / yesterday_close) * 100 if yesterday_close != 0 else 0

print(f"\n📌 实时行情 ({name} - {code})")
print(f"   当前价: {current_price:.2f} 元")
print(f"   昨收:   {yesterday_close:.2f} 元")
print(f"   今开:   {open_price:.2f} 元")
print(f"   涨跌:   {change:+.2f} ({change_pct:+.2f}%)")
print(f"   成交量: {volume:,} 手")

# 1.2 历史K线 (前复权日线, 最近250个交易日)
kline_url = f"http://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=sh{code},day,,,250,qfq"
r = requests.get(kline_url, timeout=15)
data = r.json()
kline_data = data.get('data', {}).get(f'sh{code}', {}).get('qfqday', [])

print(f"\n📈 历史K线数据: {len(kline_data)} 条")

# 转为 DataFrame - 处理可变长度行
kline_parsed = []
for row in kline_data:
    if len(row) >= 6:
        kline_parsed.append(row[:6])

df = pd.DataFrame(kline_parsed, columns=['date', 'open', 'close', 'high', 'low', 'volume'])
for col in ['open', 'close', 'high', 'low', 'volume']:
    df[col] = df[col].astype(float)
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('date').reset_index(drop=True)

print(f"   时间范围: {df['date'].iloc[0].strftime('%Y-%m-%d')} ~ {df['date'].iloc[-1].strftime('%Y-%m-%d')}")
print(f"   最新收盘价: {df['close'].iloc[-1]:.2f} 元")

# ============================================================
# 2. 技术指标分析
# ============================================================
print(f"\n{'=' * 60}")
print("📐 技术指标分析")
print("=" * 60)

# 用 stockstats 计算技术指标
try:
    sdf = StockDataFrame.from_pandas(df[['date', 'open', 'high', 'low', 'close', 'volume']])
    df['ma5'] = sdf['ma_5']
    df['ma10'] = sdf['ma_10']
    df['ma20'] = sdf['ma_20']
    df['ma60'] = sdf['ma_60']
    df['rsi_6'] = sdf['rsi_6']
    df['rsi_12'] = sdf['rsi_12']
    df['rsi_24'] = sdf['rsi_24']
    df['macd_dif'] = sdf['macd']
    df['macd_dea'] = sdf['macd_signal']
    df['macd_hist'] = df['macd_dif'] - df['macd_dea']
    df['boll_upper'] = sdf['boll_upper']
    df['boll_lower'] = sdf['boll_lower']
    df['boll_mid'] = sdf['boll_mid']
    has_stockstats = True
    
    # 最新技术指标
    latest = df.iloc[-1]
    print(f"\n📊 均线系统:")
    print(f"   MA5:   {latest['ma5']:.2f}  MA10:  {latest['ma10']:.2f}  MA20:  {latest['ma20']:.2f}  MA60:  {latest['ma60']:.2f}")
    price = latest['close']
    if price > latest['ma5'] > latest['ma10'] > latest['ma20']:
        ma_signal = "📈 多头排列 (短期均线在长期均线之上)"
    elif price < latest['ma5'] < latest['ma10'] < latest['ma20']:
        ma_signal = "📉 空头排列 (短期均线在长期均线之下)"
    else:
        ma_signal = "🔄 交叉信号 (均线缠绕，方向不明)"
    print(f"   信号: {ma_signal}")
    
    print(f"\n📊 RSI (相对强弱):")
    print(f"   RSI6:  {latest['rsi_6']:.1f}  RSI12: {latest['rsi_12']:.1f}  RSI24: {latest['rsi_24']:.1f}")
    if latest['rsi_6'] > 80:
        rsi_signal = "⚠️ 超买 (RSI > 80)"
    elif latest['rsi_6'] < 20:
        rsi_signal = "🔻 超卖 (RSI < 20)"
    else:
        rsi_signal = "✅ 正常区间"
    print(f"   信号: {rsi_signal}")
    
    print(f"\n📊 MACD:")
    print(f"   DIF: {latest['macd_dif']:.4f}  DEA: {latest['macd_dea']:.4f}  HIST: {latest['macd_hist']:.4f}")
    if latest['macd_dif'] > latest['macd_dea'] and latest['macd_hist'] > 0:
        macd_signal = "📈 金叉 (DIF > DEA，上涨信号)"
    elif latest['macd_dif'] < latest['macd_dea'] and latest['macd_hist'] < 0:
        macd_signal = "📉 死叉 (DIF < DEA，下跌信号)"
    else:
        macd_signal = "🔄 交叉中"
    print(f"   信号: {macd_signal}")
    
    print(f"\n📊 布林带:")
    print(f"   上轨: {latest['boll_upper']:.2f}  中轨: {latest['boll_mid']:.2f}  下轨: {latest['boll_lower']:.2f}")
    boll_signal = "上轨" if latest['close'] > latest['boll_upper'] else ("下轨" if latest['close'] < latest['boll_lower'] else "通道内")
    print(f"   信号: 价格在 {boll_signal}")
    
    # stockstats 可用标志
    has_stockstats = True
    
except Exception as e:
    print(f"   ⚠️ 技术指标计算警告: {e}")
    has_stockstats = False

# 补充简单的技术指标
if not has_stockstats:
    df['ma5'] = df['close'].rolling(5).mean()
    df['ma10'] = df['close'].rolling(10).mean()
    df['ma20'] = df['close'].rolling(20).mean()
    df['ma60'] = df['close'].rolling(60).mean()
    
    # RSI 手动计算
    delta = df['close'].diff()
    gain = delta.clip(lower=0)
    loss = (-delta.clip(upper=0))
    avg_gain = gain.rolling(6).mean()
    avg_loss = loss.rolling(6).mean()
    rs = avg_gain / avg_loss
    df['rsi_6'] = 100 - (100 / (1 + rs))
    
    latest = df.iloc[-1]
    print(f"   MA5: {latest['ma5']:.2f}  MA10: {latest['ma10']:.2f}  MA20: {latest['ma20']:.2f}  MA60: {latest['ma60']:.2f}")

# ============================================================
# 3. LSTM 预测
# ============================================================
print(f"\n{'=' * 60}")
print("🧠 LSTM 深度学习预测")
print("=" * 60)

# 准备数据
scaler = MinMaxScaler(feature_range=(0, 1))
# 归一化
df_scaled = pd.DataFrame(scaler.fit_transform(df[['close']]), columns=['close'])

timestamp = 60  # 用前60天数据预测
future_days = 5  # 预测未来5天

def create_dataset(df, timestamp):
    X, Y = [], []
    for i in range(len(df) - timestamp):
        X.append(df.iloc[i:i+timestamp].values)
        Y.append(df.iloc[i+timestamp].values[0])
    return np.array(X), np.array(Y)

X, y = create_dataset(df_scaled, timestamp)

# 训练/测试分割 (80/20)
train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

print(f"   数据窗口: {timestamp} 天")
print(f"   训练集: {len(X_train)} 条, 测试集: {len(X_test)} 条")

# 构建 LSTM 模型
tf.random.set_seed(42)
np.random.seed(42)

model = tf.keras.Sequential([
    tf.keras.layers.LSTM(64, input_shape=(timestamp, 1), return_sequences=True),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.LSTM(32, return_sequences=False),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dense(1)
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='mean_squared_error'
)

print(f"\n🔄 训练 LSTM 模型...")
history = model.fit(
    X_train, y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.1,
    verbose=0,
    callbacks=[tf.keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True)]
)

# 评估
train_pred = model.predict(X_train, verbose=0).flatten()
test_pred = model.predict(X_test, verbose=0).flatten()

# 反归一化
def inverse_transform(scaler, arr):
    return scaler.inverse_transform(arr.reshape(-1, 1)).flatten()

y_train_inv = inverse_transform(scaler, y_train)
y_test_inv = inverse_transform(scaler, y_test)
train_pred_inv = inverse_transform(scaler, train_pred)
test_pred_inv = inverse_transform(scaler, test_pred)

# MAPE
def mape(real, pred):
    return np.mean(np.abs((real - pred) / real)) * 100

train_mape = mape(y_train_inv, train_pred_inv)
test_mape = mape(y_test_inv, test_pred_inv)

print(f"\n📊 模型评估:")
print(f"   训练集 MAPE: {train_mape:.2f}%")
print(f"   测试集 MAPE: {test_mape:.2f}%")
print(f"   最终损失: {history.history['loss'][-1]:.6f}")

# ============================================================
# 4. 预测未来5天
# ============================================================
print(f"\n{'=' * 60}")
print(f"🔮 未来 {future_days} 天价格预测")
print("=" * 60)

# 递归预测
last_window = df_scaled['close'].values[-timestamp:].reshape(1, timestamp, 1)
predictions = []

for i in range(future_days):
    pred = model.predict(last_window, verbose=0)[0][0]
    predictions.append(pred)
    # 更新窗口
    last_window = np.roll(last_window[0], shift=-1)
    last_window[-1] = pred
    last_window = last_window.reshape(1, timestamp, 1)

pred_prices = inverse_transform(scaler, np.array(predictions))
current = df['close'].iloc[-1]

# 生成预测日期
last_date = df['date'].iloc[-1]
from datetime import timedelta
pred_dates = [last_date + timedelta(days=(i+1)) for i in range(future_days)]

print(f"\n   当前价: {current:.2f} 元")
for i, (date, price) in enumerate(zip(pred_dates, pred_prices)):
    change = price - current
    change_pct = (price - current) / current * 100
    trend = "📈" if change > 0 else "📉"
    print(f"   {date.strftime('%m-%d')}: {price:.2f} 元 ({change:+.2f}, {change_pct:+.1f}%) {trend}")

avg_pred = np.mean(pred_prices)
if avg_pred > current:
    outlook = "📈 看涨趋势"
elif avg_pred < current:
    outlook = "📉 看跌趋势"
else:
    outlook = "➡️ 震荡趋势"
print(f"\n   综合预测: {outlook}")

# ============================================================
# 5. 综合评级
# ============================================================
print(f"\n{'=' * 60}")
print("📋 综合投资评级")
print("=" * 60)

score = 0
signals = []

# 均线得分
if has_stockstats:
    if latest['close'] > latest['ma5']:
        score += 1; signals.append("✓ 价格在5日均线之上")
    if latest['ma5'] > latest['ma10']:
        score += 1; signals.append("✓ 5日均线上穿10日均线")
    if latest['ma10'] > latest['ma20']:
        score += 1; signals.append("✓ 10日均线上穿20日均线")
    if latest['close'] > latest['boll_upper']:
        score -= 1; signals.append("⚠ 价格突破布林带上轨 (超买)")
    elif latest['close'] < latest['boll_lower']:
        score += 1; signals.append("✓ 价格接近布林带下轨 (超卖)")
    if latest['rsi_6'] < 30:
        score += 1; signals.append("✓ RSI低于30 (超卖反弹机会)")
    elif latest['rsi_6'] > 70:
        score -= 1; signals.append("⚠ RSI高于70 (超买回调风险)")
    if latest['macd_dif'] > latest['macd_dea']:
        score += 1; signals.append("✓ MACD金叉")
    else:
        score -= 1; signals.append("⚠ MACD死叉")

# 预测趋势得分
if avg_pred > current:
    score += 2; signals.append("✓ LSTM预测未来5天上涨")
else:
    score -= 1; signals.append("⚠ LSTM预测未来5天下跌")

# 评级
if score >= 5:
    rating = "⭐⭐⭐⭐⭐ 强烈推荐买入"
elif score >= 3:
    rating = "⭐⭐⭐⭐ 推荐买入"
elif score >= 1:
    rating = "⭐⭐⭐ 谨慎买入"
elif score >= -1:
    rating = "⭐⭐ 观望"
elif score >= -3:
    rating = "⭐ 谨慎持有"
else:
    rating = "❌ 建议卖出/观望"

print(f"\n   📊 综合评分: {score} 分")
print(f"   📌 投资评级: {rating}")
print(f"\n   信号详情:")
for s in signals:
    print(f"   {s}")

# ============================================================
# 6. 可视化
# ============================================================
fig, axes = plt.subplots(3, 1, figsize=(16, 14), gridspec_kw={'height_ratios': [3, 1, 1]})
plt.rcParams['font.sans-serif'] = ['Arial', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 6.1 价格走势 + 预测
ax1 = axes[0]
ax1.plot(df['date'], df['close'], color='#2196F3', linewidth=1.5, label='收盘价', alpha=0.8)
if has_stockstats:
    ax1.plot(df['date'], latest['ma5'], color='#FF9800', linewidth=1, alpha=0.7, label='MA5')
    ax1.plot(df['date'], latest['ma20'], color='#9C27B0', linewidth=1, alpha=0.7, label='MA20')
    ax1.fill_between(df['date'], latest['boll_upper'], latest['boll_lower'], alpha=0.1, color='green', label='布林带')

# 预测线
ax1.plot(pred_dates, pred_prices, color='#FF5722', linewidth=2.5, linestyle='--', marker='o', markersize=8, label='LSTM预测')
ax1.axvline(x=last_date, color='gray', linestyle=':', linewidth=1, alpha=0.5)
ax1.set_title(f'大秦铁路 ({code}) 价格走势与LSTM预测', fontsize=14, fontweight='bold')
ax1.set_ylabel('价格 (元)')
ax1.legend(loc='upper left', fontsize=9)
ax1.grid(True, alpha=0.3)

# 标注预测值
for date, price in zip(pred_dates, pred_prices):
    ax1.annotate(f'{price:.2f}', xy=(date, price), xytext=(5, 5),
                textcoords='offset points', fontsize=9, color='#FF5722', fontweight='bold')

# 6.2 技术指标 (RSI + MACD)
ax2 = axes[1]
if has_stockstats:
    ax2.fill_between(df['date'], 0, latest['macd_hist'],
                    where=(latest['macd_hist'] >= 0), color='#4CAF50', alpha=0.5, label='MACD HIST (+)')
    ax2.fill_between(df['date'], 0, latest['macd_hist'],
                    where=(latest['macd_hist'] < 0), color='#F44336', alpha=0.5, label='MACD HIST (-)')
    ax2.plot(df['date'], latest['macd_dif'], color='#2196F3', linewidth=1, label='DIF')
    ax2.plot(df['date'], latest['macd_dea'], color='#FF9800', linewidth=1, label='DEA')
    ax2.axhline(y=0, color='gray', linewidth=0.5)
ax2.set_title('MACD 指标', fontsize=12)
ax2.legend(loc='upper left', fontsize=8)
ax2.grid(True, alpha=0.3)

# 6.3 损失曲线
ax3 = axes[2]
ax3.plot(history.history['loss'], color='#2196F3', linewidth=1.5, label='训练损失')
ax3.plot(history.history['val_loss'], color='#FF5722', linewidth=1.5, label='验证损失')
ax3.set_title('LSTM 训练损失曲线', fontsize=12)
ax3.set_xlabel('Epoch')
ax3.set_ylabel('MSE Loss')
ax3.legend(fontsize=8)
ax3.grid(True, alpha=0.3)

plt.tight_layout()
output_path = '/Users/frank/a-stock-analysis.png'
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"\n📈 图表已保存: {output_path}")
plt.close()

# 保存分析结果
result = {
    'code': code,
    'name': name,
    'current_price': float(current_price),
    'yesterday_close': float(yesterday_close),
    'change': float(change),
    'change_pct': float(change_pct),
    'predictions': [{'date': d.strftime('%Y-%m-%d'), 'price': round(float(p), 2), 'change_pct': round(float((p-current)/current*100), 1)} for d, p in zip(pred_dates, pred_prices)],
    'avg_predicted': round(float(avg_pred), 2),
    'test_mape': round(float(test_mape), 2),
    'rating': rating,
    'score': int(score)
}

import json
with open('/Users/frank/a-stock-result.json', 'w', encoding='utf-8') as f:
    json.dump(result, f, ensure_ascii=False, indent=2)

print(f"📊 分析结果已保存")
print(f"\n{'=' * 60}")
print("✅ 分析完成!")
print("=" * 60)