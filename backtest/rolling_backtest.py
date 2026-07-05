#!/usr/bin/env python3
"""
🎯 滚动回测测试框架 - 大秦铁路 (601006)

设计思路:
  - 训练窗口: 2周 (10个交易日)
  - 预测目标: 下周 (5个交易日)
  - 滚动步长: 1周
  - 测试区间: 4月~6月

  Step 1: 4月W1+W2 训练 → 预测 4月W3 → 验证
  Step 2: 4月W2+W3 训练 → 预测 4月W4 → 验证
  Step 3: 4月W3+W4 训练 → 预测 5月W1 → 验证
  ...
  Step N: 一直跑到6月结束

  每个Step独立训练，避免数据泄露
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
WEEK_DAYS = 5           # 每周交易日数
TRAIN_WEEKS = 2         # 训练窗口(周)
PREDICT_WEEKS = 1       # 预测窗口(周)
ROLL_STEP = 1           # 滚动步长(周)
STOCK_CODE = '601006'
STOCK_NAME = '大秦铁路'

print("=" * 70)
print(f"🎯 滚动回测测试框架 - {STOCK_NAME} ({STOCK_CODE})")
print("=" * 70)
print(f"   训练窗口: {TRAIN_WEEKS}周 ({TRAIN_WEEKS*WEEK_DAYS}交易日)")
print(f"   预测窗口: {PREDICT_WEEKS}周 ({PREDICT_WEEKS*WEEK_DAYS}交易日)")
print(f"   滚动步长: {ROLL_STEP}周 ({ROLL_STEP*WEEK_DAYS}交易日)")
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

# 只取 4-6月数据
df = df[(df['date'] >= '2025-04-01') & (df['date'] <= '2025-06-30')].reset_index(drop=True)
print(f"\n📈 测试数据: {len(df)} 个交易日")
print(f"   起始: {df['date'].iloc[0].strftime('%Y-%m-%d')}")
print(f"   结束: {df['date'].iloc[-1].strftime('%Y-%m-%d')}")

# 计算周分组
df['week'] = ((df['date'] - df['date'].min()).dt.days // 5) + 1

# 确定滚动范围
min_train = TRAIN_WEEKS * WEEK_DAYS
total_days = len(df)
if total_days < min_train + PREDICT_WEEKS * WEEK_DAYS:
    print(f"\n❌ 数据不足: 需要至少 {min_train + PREDICT_WEEKS * WEEK_DAYS} 天，实际 {total_days} 天")
    exit(1)

# ============================================================
# 模型定义
# ============================================================

def mape(true, pred):
    """计算 MAPE"""
    return np.mean(np.abs((true - pred) / true)) * 100

def anchor(signal, weight):
    """锚定平滑"""
    buffer = []
    last = signal[0]
    for i in signal:
        smoothed = last * weight + (1 - weight) * i
        buffer.append(smoothed)
        last = smoothed
    return buffer

# --- Model 1: 我的LSTM (10天窗口, 双层) ---
def model1_lstm_build_and_predict(train_close, pred_days, window=10):
    tf.random.set_seed(42)
    # 动态调整窗口: 至少留出2个训练样本
    max_window = len(train_close) - 2
    window = min(window, max(3, max_window))
    if len(train_close) < window + 2:
        raise ValueError(f"Data too short: need {window+2}, have {len(train_close)}")

    scaler = MinMaxScaler(feature_range=(0, 1))
    train_scaled = scaler.fit_transform(train_close.reshape(-1, 1))

    X, Y = [], []
    for i in range(len(train_scaled) - window):
        X.append(train_scaled[i:i+window])
        Y.append(train_scaled[i+window])
    if len(X) == 0:
        raise ValueError(f"Window {window} too large for {len(train_scaled)} data points")
    X, Y = np.array(X), np.array(Y)

    model = tf.keras.Sequential([
        tf.keras.layers.LSTM(64, input_shape=(window, 1), return_sequences=True),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.LSTM(32, return_sequences=False),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(16, activation='relu'),
        tf.keras.layers.Dense(1)
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss='mse')
    model.fit(X, Y, epochs=100, batch_size=max(4, len(X)//4), verbose=0,
              callbacks=[tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)])

    last_window = train_scaled[-window:]
    preds = []
    for _ in range(pred_days):
        pred = model.predict(last_window.reshape(1, window, 1), verbose=0)[0][0]
        preds.append(pred)
        last_window = np.roll(last_window, shift=-1)
        last_window[-1] = pred
        last_window = last_window.reshape(window, 1)

    return scaler.inverse_transform(np.array(preds).reshape(-1, 1)).flatten()

# --- Model 2: Stock-Prediction-Models LSTM (5天窗口, 状态传递, 锚定平滑) ---
def model2_spm_build_and_predict(train_close, pred_days, timestamp=5):
    tf.random.set_seed(42)
    scaler = MinMaxScaler(feature_range=(0, 1))
    train_log = scaler.fit_transform(train_close.reshape(-1, 1))

    X, Y = [], []
    for i in range(len(train_log) - timestamp):
        X.append(train_log[i:i+timestamp])
        Y.append(train_log[i+timestamp])
    X, Y = np.array(X), np.array(Y)

    model = tf.keras.Sequential([
        tf.keras.layers.LSTM(128, input_shape=(timestamp, 1)),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(1)
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(0.01), loss='mse')
    model.fit(X, Y, epochs=100, batch_size=max(4, len(X)//4), verbose=0,
              callbacks=[tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)])

    last_window2 = train_log[-timestamp:]
    preds = []
    for _ in range(pred_days):
        pred = model.predict(last_window2.reshape(1, timestamp, 1), verbose=0)[0][0]
        preds.append(pred)
        last_window2 = np.roll(last_window2, shift=-1)
        last_window2[-1] = pred
        last_window2 = last_window2.reshape(timestamp, 1)

    raw = scaler.inverse_transform(np.array(preds).reshape(-1, 1)).flatten()
    smooth = anchor(raw, 0.3)
    return smooth

# --- Model 3: Random Forest (多因子) ---
def model3_rf_build_and_predict(train_df, pred_days):
    """基于完整数据特征，每次只取当前窗口训练"""
    def build_features(data):
        d = data.copy()
        d['ma5'] = d['close'].rolling(5).mean()
        # 只有足够数据才计算ma10
        if len(data) >= 8:
            d['ma10'] = d['close'].rolling(8).mean()  # 用8天替代10天
        d['pct_chg'] = d['close'].pct_change()
        if len(data) >= 5:
            d['vol_ratio'] = d['volume'] / d['volume'].rolling(5).mean()
        d['amplitude'] = (d['high'] - d['low']) / d['close']
        if len(data) >= 6:
            delta = d['close'].diff()
            gain = delta.clip(lower=0).rolling(5).mean()  # 用5天替代6天
            loss = (-delta.clip(upper=0)).rolling(5).mean()
            rs = gain / loss.replace(0, np.nan)
            d['rsi6'] = 100 - 100 / (1 + rs)
        return d

    features = build_features(train_df)
    cols = ['open','close','high','low','volume','ma5','pct_chg','amplitude']
    # 只取保证不空的列
    extra_cols = ['ma10', 'vol_ratio', 'rsi6']
    for c in extra_cols:
        if c in features.columns and not features[c].isna().all():
            cols.append(c)

    feat = features[cols].dropna()
    target = features['close'].shift(-1).dropna()
    feat = feat.iloc[:len(target)]
    target = target.iloc[:len(feat)]

    if len(feat) < 3:
        return None, None

    rf = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42)
    rf.fit(feat, target)

    # 预测时：用最后一条特征预测下一天，然后滚动更新
    last_row = feat.iloc[-1:].copy()
    predictions = []
    for _ in range(pred_days):
        pred = rf.predict(last_row)[0]
        predictions.append(pred)
        last_row = last_row.copy()
        last_row['close'] = pred
        last_row['pct_chg'] = pred / last_row['close'].iloc[0] if last_row['close'].iloc[0] != 0 else 0
        last_row['amplitude'] = last_row['amplitude'] * 0.5

    return np.array(predictions), None

# ============================================================
# 滚动回测主循环
# ============================================================
print(f"\n{'=' * 70}")
print("🔄 开始滚动回测...")
print("=" * 70)

results_log = []

train_window = TRAIN_WEEKS * WEEK_DAYS
pred_window = PREDICT_WEEKS * WEEK_DAYS
roll_days = ROLL_STEP * WEEK_DAYS

start_idx = 0
end_idx = total_days - pred_window

step = 0
while start_idx + train_window < end_idx:
    step += 1

    # 确定窗口
    train_start = start_idx
    train_end = start_idx + train_window
    pred_start = train_end
    pred_end = pred_start + pred_window

    train_data = df.iloc[train_start:train_end].copy()
    pred_data = df.iloc[pred_start:pred_end].copy()

    if len(train_data) < 8 or len(pred_data) < 3:
        start_idx += roll_days
        continue

    # 预测目标: 下一周的每天收盘价
    y_true = pred_data['close'].values
    n_pred = len(y_true)

    train_close = train_data['close'].values

    # 模型1: 我的LSTM
    try:
        preds1 = model1_lstm_build_and_predict(train_close, n_pred, window=min(10, len(train_close)))
        mape1 = mape(y_true, preds1)
        model1_ok = True
    except Exception as e:
        preds1 = None
        mape1 = 999
        model1_ok = False
        if step <= 2:
            print(f"    M1 error: {e}")

    # 模型2: SPM LSTM
    try:
        preds2 = model2_spm_build_and_predict(train_close, n_pred, timestamp=min(5, len(train_close)-1))
        mape2 = mape(y_true, preds2)
        model2_ok = True
    except Exception as e:
        preds2 = None
        mape2 = 999
        model2_ok = False
        if step <= 2:
            print(f"    M2 error: {e}")

    # 模型3: Random Forest
    try:
        preds3, _ = model3_rf_build_and_predict(train_data, n_pred)
        if preds3 is not None and len(preds3) == len(y_true):
            mape3 = mape(y_true, preds3)
            model3_ok = True
        else:
            mape3 = 999
            model3_ok = False
            if step <= 2:
                print(f"    M3 invalid predictions: len={len(preds3) if preds3 is not None else 'None'}")
    except Exception as e:
        preds3 = None
        mape3 = 999
        model3_ok = False
        if step <= 2:
            print(f"    M3 error: {e}")

    # 记录
    week_dates = pred_data['date'].dt.strftime('%m-%d').tolist()
    true_prices = y_true.tolist()
    pred1_prices = preds1.tolist() if preds1 is not None else [None]*n_pred
    pred2_prices = list(preds2) if preds2 is not None else [None]*n_pred
    pred3_prices = preds3.tolist() if preds3 is not None else [None]*n_pred

    log_entry = {
        'step': step,
        'train_week': f"W{train_data['week'].iloc[0]}-W{train_data['week'].iloc[-1]}",
        'pred_weeks': week_dates,
        'true': true_prices,
        'm1_pred': pred1_prices,
        'm2_pred': pred2_prices,
        'm3_pred': pred3_prices,
        'm1_mape': mape1,
        'm2_mape': mape2,
        'm3_mape': mape3,
        'm1_ok': model1_ok,
        'm2_ok': model2_ok,
        'm3_ok': model3_ok,
    }
    results_log.append(log_entry)

    # 打印每步结果
    avg_true = np.mean(y_true)
    print(f"\nStep {step}: 训练{train_data['date'].iloc[0].strftime('%m/%d')}~{train_data['date'].iloc[-1].strftime('%m/%d')} → "
          f"预测{' '.join(week_dates)}")
    print(f"  真实均价: {avg_true:.2f}元 | "
          f"M1(MAPE={mape1:.1f}%){'✅' if model1_ok else '❌'} | "
          f"M2(MAPE={mape2:.1f}%){'✅' if model2_ok else '❌'} | "
          f"M3(MAPE={mape3:.1f}%){'✅' if model3_ok else '❌'}")

    start_idx += roll_days

print(f"\n{'=' * 70}")
print(f"✅ 滚动回测完成，共 {step} 步")
print("=" * 70)

# ============================================================
# 汇总评分
# ============================================================
print(f"\n{'=' * 70}")
print("📊 模型评分汇总")
print("=" * 70)

def score_model(logs, key):
    valid = [l[key] for l in logs if l[key] < 999]
    if len(valid) == 0:
        return {'success': 0, 'success_rate': 0, 'mape_avg': 999, 'mape_min': 999, 'mape_max': 999, 'mape_std': 0, 'total': len(logs)}
    return {
        'success': len(valid),
        'total': len(logs),
        'success_rate': len(valid)/len(logs)*100,
        'mape_avg': np.mean(valid),
        'mape_min': np.min(valid),
        'mape_max': np.max(valid),
        'mape_std': np.std(valid),
    }

score1 = score_model(results_log, 'm1_mape')
score2 = score_model(results_log, 'm2_mape')
score3 = score_model(results_log, 'm3_mape')

# 综合评分公式: 成功率(40%) + MAPE倒数权重(60%)
# 成功率越高越好，MAPE越低越好
def composite_score(stats):
    if stats['success'] == 0:
        return 0
    success_weight = stats['success_rate'] * 0.4  # 0-40分
    mape_score = max(0, (10 - stats['mape_avg'])) * 6  # MAPE越低分越高, 0-60分
    return round(success_weight + mape_score, 2)

comp1 = composite_score(score1)
comp2 = composite_score(score2)
comp3 = composite_score(score3)

print(f"{'指标':<25} {'Model 1 我的LSTM':>15} {'Model 2 SPM-LSTM':>15} {'Model 3 RF':>12}")
print("-" * 70)
print(f"{'成功率':<25} {score1['success_rate']:>14.1f}% {score2['success_rate']:>14.1f}% {score3['success_rate']:>11.1f}%")
print(f"{'MAPE平均':<25} {score1['mape_avg']:>14.2f}% {score2['mape_avg']:>14.2f}% {score3['mape_avg']:>11.2f}%")
print(f"{'MAPE最小':<25} {score1['mape_min']:>14.2f}% {score2['mape_min']:>14.2f}% {score3['mape_min']:>11.2f}%")
print(f"{'MAPE最大':<25} {score1['mape_max']:>14.2f}% {score2['mape_max']:>14.2f}% {score3['mape_max']:>11.2f}%")
print(f"{'MAPE标准差':<25} {score1['mape_std']:>14.2f}% {score2['mape_std']:>14.2f}% {score3['mape_std']:>11.2f}%")
print("-" * 70)
print(f"{'综合评分':<25} {comp1:>14.2f} {comp2:>14.2f} {comp3:>11.2f}")
print("-" * 70)

scores = {'M1': comp1, 'M2': comp2, 'M3': comp3}
best = max(scores, key=scores.get)
print(f"\n🏆 最佳模型: {best}")
print(f"   综合评分: {scores[best]:.2f}")

# 排名
ranking = sorted(scores.items(), key=lambda x: x[1], reverse=True)
print(f"\n📋 排名:")
for i, (name, s) in enumerate(ranking, 1):
    medal = '🥇' if i == 1 else '🥈' if i == 2 else '🥉'
    print(f"   {medal} {name}: {s:.2f}分")

# ============================================================
# 可视化
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
plt.rcParams['font.sans-serif'] = ['Arial']

# 图1: 每步MAPE对比
ax1 = axes[0][0]
steps = [l['step'] for l in results_log]

# 填充空列表
max_len = len(results_log)
x = np.arange(max_len)
width = 0.25

# 只有有效的步骤才画
valid1_idx = [i for i, l in enumerate(results_log) if l['m1_ok']]
valid1_vals = [results_log[i]['m1_mape'] for i in valid1_idx]
valid2_idx = [i for i, l in enumerate(results_log) if l['m2_ok']]
valid2_vals = [results_log[i]['m2_mape'] for i in valid2_idx]
valid3_idx = [i for i, l in enumerate(results_log) if l['m3_ok']]
valid3_vals = [results_log[i]['m3_mape'] for i in valid3_idx]

if valid1_vals:
    ax1.bar([valid1_idx[i]-width for i in range(len(valid1_vals))], valid1_vals, width, color='#2196F3', label=f'M1 我的LSTM (n={len(valid1_vals)})', alpha=0.8)
if valid2_vals:
    ax1.bar([valid2_idx[i] for i in range(len(valid2_vals))], valid2_vals, width, color='#FF5722', label=f'M2 SPM-LSTM (n={len(valid2_vals)})', alpha=0.8)
if valid3_vals:
    ax1.bar([valid3_idx[i]+width for i in range(len(valid3_vals))], valid3_vals, width, color='#4CAF50', label=f'M3 RF (n={len(valid3_vals)})', alpha=0.8)
ax1.set_title('每步 MAPE 对比', fontsize=13)
ax1.set_ylabel('MAPE (%)')
ax1.set_xlabel('滚动步数')
ax1.legend(fontsize=8)
ax1.grid(True, alpha=0.3)
ax1.axhline(y=np.mean([v for val in [valid1_vals, valid2_vals, valid3_vals] for v in val]), color='gray', linestyle='--', alpha=0.5)

# 图2: 平均MAPE柱状图
ax2 = axes[0][1]
models = ['M1 我的LSTM', 'M2 SPM-LSTM', 'M3 RF']
mape_avgs = [score1['mape_avg'], score2['mape_avg'], score3['mape_avg']]
success_rates = [score1['success_rate'], score2['success_rate'], score3['success_rate']]
colors = ['#2196F3', '#FF5722', '#4CAF50']
# 只显示成功的模型
valid_models = [(m, s, r) for m, s, r in zip(models, mape_avgs, success_rates) if s < 999]
if len(valid_models) > 0:
    bars = ax2.bar([m for m,_,_ in valid_models], [s for _,s,_ in valid_models], color=[colors[models.index(m)] for m,_,_ in valid_models], alpha=0.8, edgecolor='black', linewidth=1.5)
    for bar, (m, val, sr) in zip(bars, valid_models):
        ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                 f'{val:.2f}%\n({sr:.0f}%)', ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax2.set_title('平均 MAPE (成功率%)', fontsize=13)
    ax2.set_ylabel('MAPE (%)')
    ax2.grid(True, alpha=0.3, axis='y')

# 图3: 综合评分
ax3 = axes[1][0]
comp_scores = [comp1, comp2, comp3]
best_idx = comp_scores.index(max(comp_scores))
bar_colors = ['#FFD700' if i == best_idx else c for i, c in enumerate(colors)]
bars = ax3.bar(models, comp_scores, color=bar_colors, alpha=0.8, edgecolor='black', linewidth=1.5)
for bar, val in zip(bars, comp_scores):
    ax3.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.3,
             f'{val:.1f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
ax3.set_title('综合评分 (成功率40% + 精度60%)', fontsize=13)
ax3.set_ylabel('评分')
ax3.grid(True, alpha=0.3, axis='y')

# 图4: 成功率对比
ax4 = axes[1][1]
success_list = [score1['success'], score2['success'], score3['success']]
total = len(results_log)
bars = ax4.bar(models, success_list, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
ax4.axhline(y=total, color='red', linestyle='--', alpha=0.5, label=f'总步数={total}')
for bar, val, sr in zip(bars, success_list, success_rates):
    ax4.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.1,
             f'{val}/{total}\n({sr:.0f}%)', ha='center', va='bottom', fontsize=10, fontweight='bold')
ax4.set_title('成功率对比 (成功步数/总步数)', fontsize=13)
ax4.set_ylabel('成功步数')
ax4.set_ylim(0, total + 1.5)
ax4.legend(fontsize=8)
ax4.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
output_path = '/Users/frank/rolling_backtest_result.png'
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print(f"\n📈 图表已保存: {output_path}")

# 保存详细数据
detail = {
    'config': {
        'stock': f'{STOCK_NAME} ({STOCK_CODE})',
        'train_window': f'{TRAIN_WEEKS}周',
        'predict_window': f'{PREDICT_WEEKS}周',
        'test_period': f'{df["date"].iloc[0].strftime("%Y-%m-%d")} ~ {df["date"].iloc[-1].strftime("%Y-%m-%d")}',
    },
    'results': results_log,
    'summary': {
        'M1_my_lstm': {'score': comp1, **score1},
        'M2_spm_lstm': {'score': comp2, **score2},
        'M3_random_forest': {'score': comp3, **score3},
    },
    'best_model': best,
    'ranking': ranking,
}
with open('/Users/frank/rolling_backtest_detail.json', 'w', encoding='utf-8') as f:
    json.dump(detail, f, ensure_ascii=False, indent=2)
print(f"📊 详细数据已保存: /Users/frank/rolling_backtest_detail.json")

print(f"\n{'=' * 70}")
print("✅ 滚动回测全部完成!")
print("=" * 70)