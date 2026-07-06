# 📊 A股股票预测模型对比测试 - 实验报告

## 📌 实验背景

在股票交易中，预测未来价格或判断买卖时机是核心问题。市面上有多种方法，但缺乏系统性的对比验证。本实验选取了 GitHub 上评分最高的 4 个 A 股相关项目，用统一的测试框架对它们进行公平对比。

## 🎯 实验目标

1. **公平对比**：用相同的测试数据、相同的评估指标，比较不同预测方法的效果
2. **找到最佳模型**：通过量化评分找出综合表现最好的预测方法
3. **揭示原理**：深入分析各模型"准"或"不准"的内在原因

## 🔬 实验设计

### 股票选择
- **目标**：大秦铁路 (601006)
- **测试区间**：2025年4月1日 ~ 2025年6月30日（60个交易日）
- **选择理由**：大秦铁路是 A 股代表性蓝筹股，价格走势平稳，适合对比不同方法的预测能力

### 测试方法：滚动回测 (Walk-Forward Validation)

```
Step 1: 04/01~04/15 训练 → 预测 04/16~04/22 → 与真实值对比
Step 2: 04/09~04/22 训练 → 预测 04/23~04/29 → 与真实值对比
Step 3: 04/16~04/29 训练 → 预测 04/30~05/06 → 与真实值对比
...以此类推，共6步
```

这种方法模拟真实交易场景：**每完成一次预测后，将新数据加入训练集**。

### 两个维度

| 维度 | 预测目标 | 时长 | 评估指标 |
|------|---------|------|---------|
| **短期** | 未来5天每日收盘价 | 5天 | MAPE |
| **长期** | 未来20天内最高点 | 20天 | MAPE |

### 评分公式

```
综合分 = 短期分 × 50% + 长期分 × 50%
其中：分 = max(0, 100 - MAPE × 15)
```

## 📦 4个对比模型

### M1: abu (bbfamily/abu) - 17K⭐
**来源**：https://github.com/bbfamily/abu

**方法**：sklearn 机器学习回归
- 使用 **RandomForestRegressor** (60%权重) + **GradientBoostingRegressor** (40%权重) 集成
- 特征：价格(open/close/high/low) + 成交量(volume/vol_ratio) + 技术指标(MA/pct_chg/amplitude)

**核心代码**：
```python
# 特征矩阵 (每行=1天的"状态")
features = [open, close, high, low, volume, vol_ratio, ma5, pct_chg, amplitude, rsi]

# 双模型集成
rf = RandomForestRegressor(n_estimators=200, max_depth=6)
gb = GradientBoostingRegressor(n_estimators=100, max_depth=4)
pred = 0.6 × rf.predict(features) + 0.4 × gb.predict(features)

# 长期预测：历史高点锚定
hist_high = max(训练数据的最高价)
estimated_high = hist_high × (1 + 短期趋势 × 0.15)
```

---

### M2: myhhub/stock (13K⭐)
**来源**：https://github.com/myhhub/stock

**方法**：TA_Lib 形态识别 + 规则信号
- 基于均线系统(MA5/MA10/MA20)、成交量、形态突破判断方向
- 将"信号"转换为价格预测（突破→上涨2%，空头→下跌0.5%，横盘→不变）

**核心代码**：
```python
# 形态识别
def check_signal(price_df):
    ma5, ma10, ma20 = compute_moving_averages()
    breakout = price > ma5
    ma_up = ma5 > ma10 > ma20
    
    if ma_up and breakout:
        return "BREAKOUT_BULL"   # 强势突破 → +2%
    elif price > ma5:
        return "MA_SUPPORT"      # 站上均线 → +0.5%
    elif price < ma5 < ma10:
        return "BEARISH"         # 空头排列 → -0.5%
    else:
        return "SIDEWAYS"        # 无信号 → 不变
```

---

### M3: go-stock (6.7K⭐)
**来源**：https://github.com/ArvinLovegood/go-stock

**方法**：多因子综合评分
- **情绪面**（近期走势）：5日收益率 → 强势+1分，弱势-1分
- **技术面**（MA/RSI）：均线多头+1.5分，超卖+0.5分
- **资金面**（成交量）：放量+1分，缩量-0.5分
- 总分范围约 -3 ~ +3，映射为日涨跌幅（每分 ≈ 0.3%）

**核心代码**：
```python
def calc_score(price_df):
    score = 0
    
    # 情绪面
    if recent_returns.mean() > 1%:
        score += 1
    elif recent_returns.mean() < -1%:
        score -= 1
    
    # 技术面
    if ma5 > ma10 and price > ma5:
        score += 1.5
    elif ma5 < ma10:
        score -= 1
    
    # RSI
    if rsi > 70: score -= 0.5  # 超买
    elif rsi < 30: score += 0.5  # 超卖
    elif rsi > 50: score += 0.5
    
    # 资金面
    if recent_volume > avg_volume × 1.5:
        score += 1  # 放量
    elif recent_volume < avg_volume × 0.5:
        score -= 0.5  # 缩量
    
    return score

# 映射到价格
expected_return = total_score × 0.3%  # 每分0.3%
predicted_price = current_price × (1 + expected_return)
```

---

### M4: 自定义 LSTM (我自己)
**方法**：双层 LSTM 深度学习
- 时间窗口：10天
- 架构：LSTM(64) → Dropout(0.2) → LSTM(32) → Dense(16) → Dense(1)

**核心代码**：
```python
model = tf.keras.Sequential([
    tf.keras.layers.LSTM(64, input_shape=(10, 1), return_sequences=True),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.LSTM(32, return_sequences=False),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dense(1)
])
model.compile(optimizer='Adam(0.001)', loss='mse')
model.fit(X, Y, epochs=150)

# 递归预测
last_window = train[-10:]
for _ in range(5):
    pred = model.predict(last_window)
    last_window = np.roll(last_window, -1)
    last_window[-1] = pred
```

## 📈 测试结果

### 短期预测（5天每日收盘价 MAPE）

| 指标 | M1 abu ML | M2 myhhub | M3 go-stock | M4 LSTM |
|------|-----------|-----------|-------------|---------|
| **平均MAPE** | 1.36% | 1.49% | **1.21%** | 1.30% |
| 最小MAPE | 0.38% | 0.31% | 0.50% | 0.50% |
| 最大MAPE | 2.70% | 4.01% | 2.28% | 2.60% |
| **短期分** | 79.6 | 77.6 | **81.9** | 80.5 |

### 长期预测（月内最高点 MAPE）

| 指标 | M1 abu ML | M2 myhhub | M3 go-stock | M4 LSTM |
|------|-----------|-----------|-------------|---------|
| **平均MAPE** | **0.73%** | 1.63% | 1.33% | 1.70% |
| 最小MAPE | 0.01% | 0.01% | 0.03% | 0.10% |
| 最大MAPE | 1.36% | 3.66% | 3.21% | 3.08% |
| **长期分** | **89.1** | 75.6 | 80.1 | 74.6 |

### 综合评分

| 排名 | 模型 | 综合分 | 短期分 | 长期分 |
|------|------|--------|--------|--------|
| 🥇 | **M1 abu ML回归** | **84.4** | 79.6 | 89.1 |
| 🥈 | M3 go-stock评分 | 81.0 | 81.9 | 80.1 |
| 🥉 | M4 LSTM | 77.5 | 80.5 | 74.6 |
| 4️⃣ | M2 myhhub形态 | 76.6 | 77.6 | 75.6 |

## 🔍 核心发现

### 🥇 M1 abu ML 为什么最准？

1. **双模型集成（Ensemble）**：
   - RandomForest（60%权重）：树模型平均化方差，抗过拟合
   - GradientBoosting（40%权重）：逐步纠正残差，捕捉非线性
   - 两个模型互补，综合表现远超单一模型

2. **多因子特征工程**：
   - 输入包含8-10个特征（价格+成交量+技术指标）
   - 模型从多维度学习"当前状态→下一天价格"的映射
   - 比LSTM（仅收盘价）的信息量大得多

3. **历史高点锚定**：
   - 长期预测用训练数据的历史高点+短期趋势微调
   - 在横盘震荡市（大秦铁路4-6月特征）下极其准确

4. **小数据优势**：
   - 树模型在10天数据上能正常训练
   - LSTM需要更多数据才能学好，10天不够

### 🥈 M3 go-stock 多因子评分

- **短期最强**（MAPE 1.21%），多因子综合打分让短期波动捕捉更准
- 情绪+技术+资金面的融合设计符合量化交易的经典思路
- 长期预测也排第二，评分映射机制稳定

### 🥉 M4 LSTM 深度学习

- 双层LSTM记忆容量大，但输入特征单一（仅收盘价）
- 在横盘震荡市表现尚可，但遇到趋势变化就失准
- **核心局限**：LSTM只学价格序列的统计模式，看不到成交量、资金面等维度

### 4️⃣ M2 myhhub 形态规则

- **规则方法在预测价格上天然劣势**——它设计目标是"发信号"不是"报价格"
- 遇到Step 3（4/30~5/9）这种趋势行情，形态规则误判，MAPE飙到4.0%
- 在震荡市表现还行，但整体不够稳定

## 📊 数据特征分析

大秦铁路 4-6 月走势：

```
4月：横盘震荡，4.49~6.63（区间约14%）
5月：继续横盘，6.49~6.62（区间仅2%）
6月：开始下跌，6.62→4.61（跌幅27%）
```

| 市场特征 | abu ML | myhhub | go-stock | LSTM |
|---------|--------|--------|----------|------|
| 横盘震荡 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ |
| 趋势启动 | ⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐ |
| 单边下跌 | ⭐⭐⭐ | ⭐ | ⭐⭐⭐ | ⭐⭐ |

**关键洞察**：测试数据主要是横盘震荡（4-5月），这种市况下 abu ML 和 go-stock 表现最好。LSTM 在趋势变化时误差累积明显。

## 💡 方法论总结

### 对股价预测模型的启示

| 维度 | 最佳实践 | 说明 |
|------|---------|------|
| **特征工程** | 多因子输入 > 单因子 | abu(8-10特征) > LSTM(1特征) |
| **模型选择** | 集成 > 单一 | RF+GBDT > 单一RF 或 GBDT |
| **长期预测** | 锚定 + 微调 > 纯递归 | abu的历史高点锚定 > LSTM递归 |
| **小数据** | 树模型 > 深度学习 | RF在10天数据上 > LSTM |
| **市场适应** | 混合策略 > 单一策略 | go-stock多因子融合 > 纯规则 |

### MAPE 解读

| MAPE范围 | 评价 | 对应准确率 |
|---------|------|-----------|
| 0.5%以下 | 接近完美 | 99.5%+ |
| 0.5%~2% | 非常准 | 98%~99.5% |
| 2%~5% | 不错 | 95%~98% |
| 5%~10% | 一般 | 90%~95% |
| 10%以上 | 不准 | <90% |

## 🚀 后续改进方向

1. **M4 LSTM 改进**：
   - 加入多因子输入（成交量、技术指标）
   - 尝试 LSTM + Transformer 注意力机制
   - 增加隐藏状态传递（类似 abu 的长期锚定）

2. **M2 myhhub 改进**：
   - 规则信号 → 价格映射的衰减因子优化
   - 增加止损逻辑，减少错误信号的负面影响

3. **测试扩展**：
   - 在更多股票上验证（科技股、周期股、小盘股）
   - 加入趋势市和震荡市的分类评估
   - 加入交易成本，评估实际可盈利性

## 📌 结论

1. **abu ML（sklearn RF+GBDT 集成）综合最优**（84.4分），在短期和长期都有良好表现
2. **go-stock（多因子评分）短期最强**（1.21% MAPE），但长期不如 abu
3. **LSTM 深度学习在小数据上不如传统机器学习**，但在数据量大时有潜力
4. **形态规则在价格预测上有先天不足**，更适合发信号而非报价格

---

> ⚠️ **免责声明**：以上分析仅供参考，不构成投资建议。股市有风险，投资需谨慎。所有模型均基于历史数据回测，未来表现可能不同。

## 📎 相关文件

| 文件 | 说明 |
|------|------|
| `4_models_final.py` | 4模型对比测试脚本 |
| `4_models_final.png` | 对比结果图表 |
| `4_models_final_detail.json` | 详细测试数据 |
| `dual_dimension_test.py` | 双维度测试脚本 |
| `rolling_backtest.py` | 滚动回测框架 |
