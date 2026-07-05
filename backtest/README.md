# 📊 A股股票预测模型对比测试

## 概述

本目录包含对大秦铁路 (601006) 的4种股票预测模型进行对比测试的脚本和结果。

## 测试模型

| 编号 | 项目 | Stars | 方法 | 描述 |
|------|------|-------|------|------|
| M1 | bbfamily/abu | 17K⭐ | sklearn RF+GBDT | 机器学习回归，多因子特征 |
| M2 | myhhub/stock | 13K⭐ | TA_Lib形态识别 | 规则信号转价格预测 |
| M3 | go-stock | 6.7K⭐ | 多因子综合评分 | 情绪+技术+资金面打分 |
| M4 | 自定义 | - | LSTM深度学习 | 双层LSTM递归预测 |

## 测试设计

- **股票**: 大秦铁路 (601006)
- **测试区间**: 2025年4月~6月
- **训练窗口**: 2周 (10个交易日)
- **短期预测**: 未来5天每日收盘价
- **长期预测**: 未来20天内最高点
- **评估指标**: MAPE (平均绝对百分比误差)

## 文件列表

| 文件 | 说明 |
|------|------|
| `4_models_final.py` | 4模型对比测试主脚本 |
| `4_models_final.png` | 4模型对比图表 |
| `4_models_final_detail.json` | 详细测试数据 (JSON) |
| `dual_dimension_test.py` | 双维度 (短期+长期) 测试脚本 |
| `dual_dimension_result.png` | 双维度对比图表 |
| `rolling_backtest.py` | 滚动回测框架脚本 |
| `rolling_backtest_result.png` | 滚动回测结果图表 |
| `analyze_stock.py` | 单股票分析脚本 |
| `a-stock-analysis.png` | 股票分析结果图表 |

## 测试结果

### 综合排名

| 排名 | 模型 | 综合分 | 短期MAPE | 长期MAPE |
|------|------|--------|---------|---------|
| 🥇 | M1 abu ML | 84.4 | 1.36% | **0.73%** |
| 🥈 | M3 go-stock | 81.0 | **1.21%** | 1.33% |
| 🥉 | M4 LSTM | 77.5 | 1.30% | 1.70% |
| 4️⃣ | M2 myhhub | 76.6 | 1.49% | 1.63% |

### 核心发现

1. **abu ML (M1) 综合最优** - RF+GBDT集成+历史高点锚定，长期预测最准
2. **go-stock (M3) 短期最强** - 多因子综合评分，短期MAPE最低
3. **LSTM (M4) 稳定但有限** - 深度学习在小数据上不如树模型
4. **myhhub (M2) 规则局限** - 形态识别在趋势行情下误判

## 运行方式

```bash
# 安装依赖
pip install tensorflow scikit-learn matplotlib pandas

# 运行4模型对比
python3 4_models_final.py

# 运行双维度测试
python3 dual_dimension_test.py

# 运行滚动回测
python3 rolling_backtest.py
```

## 数据来源

- 实时行情: 腾讯财经 API
- 历史K线: 腾讯财经前复权日K

---

> ⚠️ **免责声明**: 以上分析仅供参考，不构成投资建议。股市有风险，投资需谨慎。