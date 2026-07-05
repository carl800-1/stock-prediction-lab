#!/usr/bin/env python3
"""
🎯 大秦铁路 (601006) - 双维度预测测试

短期: 预测未来5天每日收盘价 (MAPE)
长期: 预测未来一个月(20天)的最高点/最低点 (MAPE)

测试设计:
  - 训练窗口: 2周 (10个交易日)
  - 短期测试: 预测5天每日收盘价
  - 长期测试: 预测20天内的最高点和最低点
  - 滚动步长: 1周
  - 测试区间: 4月~6月 (有足够数据做长期预测)
"""
import warnings
warnings.filterwarnings('ignore')

import requests, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error
import tensorflow as tf
tf.get_logger().setLevel('ERROR')

# ============================================================
# 配置
# ============================================================
WEEK_DAYS = 5
TRAIN_WEEKS = 2
SHORT_PRED = 5          # 短期: 预测5天
LONG_PRED = 20          # 长期: 预测20天 (约1个月)
ROLL_STEP = 1
STOCK_CODE = '601006'
STOCK_NAME = '大秦铁路'

print("=" * 70)
print(f"🎯 {STOCK_NAME} ({STOCK_CODE}) - 双维度预测测试")
print("=" * 70)
print(f"   训练窗口: {TRAIN_WEEKS}周 ({TRAIN_WEEKS*WEEK_DAYS}天)")
print(f"   短期预测: {SHORT_PRED}天每日收盘价")
print(f"   长期预测: {LONG_PRED}天内最高/最低点")
print("=" * 70)

# ============================================================
# 数据准备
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

# 4-6月数据
df = df[(df['date'] >= '2025-04-01') & (df['date'] <= '2025-06-30')].reset_index(drop=True)
print(f"\n📈 测试数据: {len(df)} 个交易日")
print(f"   起始: {df['date'].iloc[0].strftime('%Y-%m-%d')}")
print(f"   结束: {df['date'].iloc[-1].strftime('%Y-%m-%d')}")

# ============================================================
# 工具函数
# ============================================================
def mape(true, pred):
    return np.mean(np.abs((true - pred) / true)) * 100

def mape_single(true, pred):
    return abs(true - pred) / true * 100

def anchor(signal, weight):
    buffer = []
    last = signal[0]
    for i in signal:
        smoothed = last * weight + (1 - weight) * i
        buffer.append(smoothed)
        last = smoothed
    return buffer

# ============================================================
# 模型定义
# ============================================================

# --- Model 1: 我的LSTM ---
def m1_build(train_close, pred_days, window=8):
    tf.random.set_seed(42)
    max_window = len(train_close) - 2
    window = min(window, max(3, max_window))
    if len(train_close) < window + 2:
        raise ValueError(f"Insufficient data")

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

# --- Model 2: SPM LSTM ---
def m2_build(train_close, pred_days, timestamp=5):
    tf.random.set_seed(42)
    max_ts = len(train_close) - 2
    timestamp = min(timestamp, max(3, max_ts))

    scaler = MinMaxScaler(feature_range=(0, 1))
    train_log = scaler.fit_transform(train_close.reshape(-1, 1))

    X, Y = [], []
    for i in range(len(train_log) - timestamp):
        X.append(train_log[i:i+timestamp])
        Y.append(train_log[i+timestamp])
    X, Y = np.array(X), np.array(Y)
    if len(X) == 0:
        raise ValueError("No training samples")

    model = tf.keras.Sequential([
        tf.keras.layers.LSTM(128, input_shape=(timestamp, 1)),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(1)
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(0.01), loss='mse')
    model.fit(X, Y, epochs=150, batch_size=max(2, len(X)//2), verbose=0,
              callbacks=[tf.keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True)])

    last_window = train_log[-timestamp:]
    preds = []
    for _ in range(pred_days):
        pred = model.predict(last_window.reshape(1, timestamp, 1), verbose=0)[0][0]
        preds.append(pred)
        last_window = np.roll(last_window, shift=-1)
        last_window[-1] = pred
        last_window = last_window.reshape(timestamp, 1)

    raw = scaler.inverse_transform(np.array(preds).reshape(-1, 1)).flatten()
    return anchor(raw, 0.3)

# --- Model 3: Random Forest ---
def m3_build(train_df, pred_days):
    d = train_df.copy()
    d['ma5'] = d['close'].rolling(5).mean()
    if len(d) >= 6:
        d['ma10'] = d['close'].rolling(5).mean()  # 用5天替代
    d['pct_chg'] = d['close'].pct_change()
    d['vol_ratio'] = d['volume'] / d['volume'].rolling(3).mean()
    d['amplitude'] = (d['high'] - d['low']) / d['close']
    if len(d) >= 4:
        delta = d['close'].diff()
        gain = delta.clip(lower=0).rolling(3).mean()
        loss = (-delta.clip(upper=0)).rolling(3).mean()
        rs = gain / loss.replace(0, np.nan)
        d['rsi'] = 100 - 100 / (1 + rs)

    cols = ['open','close','high','low','volume','ma5','pct_chg','vol_ratio','amplitude']
    if 'rsi' in d.columns and not d['rsi'].isna().all():
        cols.append('rsi')

    feat = d[cols].dropna()
    target = d['close'].shift(-1).dropna()
    feat = feat.iloc[:len(target)]
    target = target.iloc[:len(feat)]

    if len(feat) < 3:
        return None

    rf = RandomForestRegressor(n_estimators=200, max_depth=5, random_state=42, n_jobs=-1)
    rf.fit(feat, target)

    last_row = feat.iloc[-1:].copy()
    predictions = []
    for _ in range(pred_days):
        pred = rf.predict(last_row)[0]
        predictions.append(pred)
        last_row = last_row.copy()
        last_row['close'] = pred
        last_row['pct_chg'] = (pred / last_row['close'].iloc[0] - 1) if last_row['close'].iloc[0] != 0 else 0
        last_row['amplitude'] = last_row['amplitude'] * 0.5

    return np.array(predictions)

# ============================================================
# 滚动测试主循环
# ============================================================
print(f"\n{'=' * 70}")
print("🔄 开始双维度滚动测试...")
print("=" * 70)

train_window = TRAIN_WEEKS * WEEK_DAYS
roll_days = ROLL_STEP * WEEK_DAYS
total_days = len(df)
min_required = train_window + max(SHORT_PRED, LONG_PRED)

if total_days < min_required:
    print(f"❌ 数据不足: 需要 {min_required} 天，实际 {total_days} 天")
    exit(1)

results_log = []
step = 0

start_idx = 0
# 长期预测需要留出足够数据，所以 end_idx 限制更严格
end_idx = total_days - LONG_PRED

while start_idx + train_window < end_idx:
    step += 1

    train_start = start_idx
    train_end = start_idx + train_window
    short_start = train_end
    short_end = short_start + SHORT_PRED
    long_start = train_end
    long_end = long_start + LONG_PRED

    if long_end > total_days:
        break

    train_data = df.iloc[train_start:train_end]
    short_true = df.iloc[short_start:short_end]['close'].values
    long_data = df.iloc[long_start:long_end]
    long_true_high = long_data['high'].max()
    long_true_low = long_data['low'].min()
    long_true_close = long_data['close'].values  # 用于每日收盘价

    train_close = train_data['close'].values

    # ============ 短期预测 ============
    # Model 1
    try:
        s1 = m1_build(train_close, SHORT_PRED, window=min(8, len(train_close)-2))
        s1_mape = mape(short_true, s1)
        s1_ok = True
    except Exception as e:
        s1 = None; s1_mape = 999; s1_ok = False

    # Model 2
    try:
        s2 = m2_build(train_close, SHORT_PRED, timestamp=min(5, len(train_close)-2))
        s2_mape = mape(short_true, s2)
        s2_ok = True
    except Exception as e:
        s2 = None; s2_mape = 999; s2_ok = False

    # Model 3
    try:
        s3 = m3_build(train_data, SHORT_PRED)
        if s3 is not None and len(s3) == len(short_true):
            s3_mape = mape(short_true, s3)
            s3_ok = True
        else:
            s3_mape = 999; s3_ok = False
    except Exception as e:
        s3 = None; s3_mape = 999; s3_ok = False

    # ============ 长期预测 (最高点) ============
    # 递归预测20天，取最大值
    try:
        l1 = m1_build(train_close, LONG_PRED, window=min(8, len(train_close)-2))
        l1_pred_high = np.max(l1)
        l1_high_mape = mape_single(long_true_high, l1_pred_high)
        l1_ok = True
    except Exception as e:
        l1 = None; l1_pred_high = None; l1_high_mape = 999; l1_ok = False

    try:
        l2 = m2_build(train_close, LONG_PRED, timestamp=min(5, len(train_close)-2))
        l2_pred_high = np.max(l2)
        l2_high_mape = mape_single(long_true_high, l2_pred_high)
        l2_ok = True
    except Exception as e:
        l2 = None; l2_pred_high = None; l2_high_mape = 999; l2_ok = False

    try:
        l3 = m3_build(train_data, LONG_PRED)
        if l3 is not None and len(l3) == LONG_PRED:
            l3_pred_high = np.max(l3)
            l3_high_mape = mape_single(long_true_high, l3_pred_high)
            l3_ok = True
        else:
            l3_high_mape = 999; l3_ok = False
    except Exception as e:
        l3 = None; l3_high_mape = 999; l3_ok = False

    # 记录
    log_entry = {
        'step': step,
        'train_start': train_data['date'].iloc[0].strftime('%m/%d'),
        'train_end': train_data['date'].iloc[-1].strftime('%m/%d'),
        'pred_short_dates': df.iloc[short_start:short_end]['date'].dt.strftime('%m-%d').tolist(),
        'pred_long_dates': df.iloc[long_start:long_end]['date'].dt.strftime('%m-%d').tolist(),
        'true_short': short_true.tolist(),
        'true_long_high': long_true_high,
        'true_long_low': long_true_low,
        's1_pred': s1.tolist() if s1 is not None else None,
        's2_pred': list(s2) if s2 is not None else None,
        's3_pred': s3.tolist() if s3 is not None else None,
        's1_mape': s1_mape, 's2_mape': s2_mape, 's3_mape': s3_mape,
        's1_ok': s1_ok, 's2_ok': s2_ok, 's3_ok': s3_ok,
        'l1_pred_high': l1_pred_high, 'l2_pred_high': l2_pred_high,
        'l1_high_mape': l1_high_mape, 'l2_high_mape': l2_high_mape,
        'l3_high_mape': l3_high_mape,
        'l1_ok': l1_ok, 'l2_ok': l2_ok, 'l3_ok': l3_ok,
    }
    results_log.append(log_entry)

    print(f"\nStep {step}: 训练{train_data['date'].iloc[0].strftime('%m/%d')}~{train_data['date'].iloc[-1].strftime('%m/%d')}")
    print(f"  短期(5天): M1={s1_mape:.1f}%{'✅' if s1_ok else '❌'} M2={s2_mape:.1f}%{'✅' if s2_ok else '❌'} M3={s3_mape:.1f}%{'✅' if s3_ok else '❌'}")
    print(f"  长期(最高点): M1={l1_high_mape:.1f}%{'✅' if l1_ok else '❌'} M2={l2_high_mape:.1f}%{'✅' if l2_ok else '❌'} M3={l3_high_mape:.1f}%{'✅' if l3_ok else '❌'}")
    print(f"    真实最高点: {long_true_high:.2f}元 | M1预测: {l1_pred_high:.2f} M2预测: {l2_pred_high:.2f}")

    start_idx += roll_days

print(f"\n{'=' * 70}")
print(f"✅ 测试完成，共 {step} 步")
print("=" * 70)

# ============================================================
# 汇总统计
# ============================================================
def score_short(logs, key):
    valid = [l[key] for l in logs if l[key] < 999]
    return {'n': len(valid), 'avg': np.mean(valid) if valid else 999,
            'min': np.min(valid) if valid else 999, 'max': np.max(valid) if valid else 999}

def score_long(logs, key):
    valid = [l[key] for l in logs if l[key] < 999]
    return {'n': len(valid), 'avg': np.mean(valid) if valid else 999,
            'min': np.min(valid) if valid else 999, 'max': np.max(valid) if valid else 999}

s1s = score_short(results_log, 's1_mape')
s2s = score_short(results_log, 's2_mape')
s3s = score_short(results_log, 's3_mape')
l1s = score_long(results_log, 'l1_high_mape')
l2s = score_long(results_log, 'l2_high_mape')
l3s = score_long(results_log, 'l3_high_mape')

print(f"\n{'=' * 70}")
print("📊 短期预测 (5天每日收盘价 MAPE)")
print("=" * 70)
header = f"{'指标':<15} {'M1 我的LSTM':>12} {'M2 SPM-LSTM':>12} {'M3 RF':>12}"
print(header)
print("-" * 55)
print(f"{'有效步数':<15} {s1s['n']:>12} {s2s['n']:>12} {s3s['n']:>12}")
print(f"{'平均MAPE':<15} {s1s['avg']:>11.2f}% {s2s['avg']:>11.2f}% {s3s['avg']:>11.2f}%")
print(f"{'最小MAPE':<15} {s1s['min']:>11.2f}% {s2s['min']:>11.2f}% {s3s['min']:>11.2f}%")
print(f"{'最大MAPE':<15} {s1s['max']:>11.2f}% {s2s['max']:>11.2f}% {s3s['max']:>11.2f}%")

print(f"\n{'=' * 70}")
print("📊 长期预测 (月内最高点 MAPE)")
print("=" * 70)
print(header)
print("-" * 55)
print(f"{'有效步数':<15} {l1s['n']:>12} {l2s['n']:>12} {l3s['n']:>12}")
print(f"{'平均MAPE':<15} {l1s['avg']:>11.2f}% {l2s['avg']:>11.2f}% {l3s['avg']:>11.2f}%")
print(f"{'最小MAPE':<15} {l1s['min']:>11.2f}% {l2s['min']:>11.2f}% {l3s['min']:>11.2f}%")
print(f"{'最大MAPE':<15} {l1s['max']:>11.2f}% {l2s['max']:>11.2f}% {l3s['max']:>11.2f}%")

# 综合评分
print(f"\n{'=' * 70}")
print("📊 综合评分 (短期50% + 长期50%)")
print("=" * 70)

def composite(s_avg, l_avg):
    # 误差越小分数越高，满分100
    s_score = max(0, 100 - s_avg * 15)
    l_score = max(0, 100 - l_avg * 3)  # 长期MAPE通常更大，权重小一点
    return round(s_score * 0.5 + l_score * 0.5, 2)

comp1 = composite(s1s['avg'], l1s['avg'])
comp2 = composite(s2s['avg'], l2s['avg'])
comp3 = composite(s3s['avg'], l3s['avg'])

print(f"{'模型':<25} {'短期评分':>10} {'长期评分':>10} {'综合':>8}")
print("-" * 55)
s1_score = max(0, 100 - s1s['avg'] * 15)
l1_score = max(0, 100 - l1s['avg'] * 3)
s2_score = max(0, 100 - s2s['avg'] * 15)
l2_score = max(0, 100 - l2s['avg'] * 3)
s3_score = max(0, 100 - s3s['avg'] * 15)
l3_score = max(0, 100 - l3s['avg'] * 3)
print(f"{'M1 我的LSTM':<25} {s1_score:>9.1f} {l1_score:>9.1f} {comp1:>7.1f}")
print(f"{'M2 SPM-LSTM':<25} {s2_score:>9.1f} {l2_score:>9.1f} {comp2:>7.1f}")
print(f"{'M3 RF':<25} {s3_score:>9.1f} {l3_score:>9.1f} {comp3:>7.1f}")

best = max([('M1', comp1), ('M2', comp2), ('M3', comp3)], key=lambda x: x[1])
print(f"\n🏆 最佳模型: {best[0]} (综合评分: {best[1]:.1f})")

# ============================================================
# 可视化
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
plt.rcParams['font.sans-serif'] = ['Arial']
colors = ['#2196F3', '#FF5722', '#4CAF50']
models = ['M1 我的LSTM', 'M2 SPM-LSTM', 'M3 RF']

# 图1: 短期MAPE
ax1 = axes[0][0]
s_mapes = [s1s['avg'], s2s['avg'], s3s['avg']]
bars = ax1.bar(models, s_mapes, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
for bar, val in zip(bars, s_mapes):
    ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.1,
             f'{val:.2f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')
ax1.set_title('短期预测 - 5天每日收盘价 MAPE', fontsize=13)
ax1.set_ylabel('MAPE (%)')
ax1.grid(True, alpha=0.3, axis='y')

# 图2: 长期MAPE
ax2 = axes[0][1]
l_mapes = [l1s['avg'], l2s['avg'], l3s['avg']]
bars = ax2.bar(models, l_mapes, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
for bar, val in zip(bars, l_mapes):
    ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.1,
             f'{val:.2f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')
ax2.set_title('长期预测 - 月内最高点 MAPE', fontsize=13)
ax2.set_ylabel('MAPE (%)')
ax2.grid(True, alpha=0.3, axis='y')

# 图3: 每步短期误差
ax3 = axes[1][0]
steps = [l['step'] for l in results_log]
x = np.arange(len(steps))
width = 0.25
ax3.bar(x - width, [l['s1_mape'] for l in results_log], width, color='#2196F3', label='M1', alpha=0.8)
ax3.bar(x, [l['s2_mape'] for l in results_log], width, color='#FF5722', label='M2', alpha=0.8)
ax3.bar(x + width, [l['s3_mape'] for l in results_log], width, color='#4CAF50', label='M3', alpha=0.8)
ax3.set_title('每步短期MAPE对比', fontsize=13)
ax3.set_ylabel('MAPE (%)')
ax3.set_xlabel('滚动步数')
ax3.set_xticks(x)
ax3.set_xticklabels([f'S{l["step"]}' for l in results_log], fontsize=8)
ax3.legend(fontsize=8)
ax3.grid(True, alpha=0.3)

# 图4: 每步长期误差
ax4 = axes[1][1]
ax4.bar(x - width, [l['l1_high_mape'] for l in results_log], width, color='#2196F3', label='M1', alpha=0.8)
ax4.bar(x, [l['l2_high_mape'] for l in results_log], width, color='#FF5722', label='M2', alpha=0.8)
ax4.bar(x + width, [l['l3_high_mape'] for l in results_log], width, color='#4CAF50', label='M3', alpha=0.8)
ax4.set_title('每步长期MAPE对比 (最高点)', fontsize=13)
ax4.set_ylabel('MAPE (%)')
ax4.set_xlabel('滚动步数')
ax4.set_xticks(x)
ax4.set_xticklabels([f'S{l["step"]}' for l in results_log], fontsize=8)
ax4.legend(fontsize=8)
ax4.grid(True, alpha=0.3)

plt.tight_layout()
output_path = '/Users/frank/dual_dimension_result.png'
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print(f"\n📈 图表已保存: {output_path}")

# 保存详细数据
detail = {
    'config': {
        'stock': f'{STOCK_NAME} ({STOCK_CODE})',
        'train_window': f'{TRAIN_WEEKS}周',
        'short_predict': f'{SHORT_PRED}天',
        'long_predict': f'{LONG_PRED}天',
        'test_period': f'{df["date"].iloc[0].strftime("%Y-%m-%d")} ~ {df["date"].iloc[-1].strftime("%Y-%m-%d")}',
        'total_steps': step,
    },
    'results': results_log,
    'summary': {
        'short_term': {
            'M1': s1s, 'M2': s2s, 'M3': s3s,
        },
        'long_term': {
            'M1': l1s, 'M2': l2s, 'M3': l3s,
        },
        'composite': {
            'M1': comp1, 'M2': comp2, 'M3': comp3,
        },
    },
    'best_model': best[0],
}
with open('/Users/frank/dual_dimension_detail.json', 'w', encoding='utf-8') as f:
    # 转换numpy类型为python原生类型
    def convert(obj):
        if isinstance(obj, (np.integer, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, list):
            return [convert(i) for i in obj]
        elif isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        return obj
    json.dump(convert(detail), f, ensure_ascii=False, indent=2)
print(f"📊 详细数据已保存: /Users/frank/dual_dimension_detail.json")

print(f"\n{'=' * 70}")
print("✅ 双维度预测测试全部完成!")
print("=" * 70)