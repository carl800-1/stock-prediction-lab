# 📈 Stock Prediction Lab

> **本项目源自 [huseinzol05/Stock-Prediction-Models](https://github.com/huseinzol05/Stock-Prediction-Models)**
>
> 衷心感谢原作者 **Husein Zolkepli** 的杰出工作！🙏
>
> 原始仓库包含丰富的机器学习和深度学习股票预测模型、交易 Agent 及仿真系统，是本项目的基础。

<p align="center">
  <a href="README.md">← 返回语言选择</a>
</p>

---

<p align="center">
  <a href="https://github.com/huseinzol05/Stock-Prediction-Models/blob/master/LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-Apache--License--2.0-yellow.svg"></a>
  <a href="#"><img src="https://img.shields.io/badge/deeplearning-30--models-success.svg"></a>
  <a href="#"><img src="https://img.shields.io/badge/agent-23--models-success.svg"></a>
  <a href="#"><img src="https://img.shields.io/badge/A%E8%82%A1%E6%B5%8B%E8%AF%95-4--models-blue.svg"></a>
</p>

---

## 项目简介

**Stock Prediction Lab** 是一个综合性的股票预测研究项目，涵盖：

- **机器学习/深度学习预测模型**：LSTM、GRU、Transformer 等 18 种模型
- **交易 Agent**：23 种强化学习交易策略（Q-Learning、Actor-Critic、进化策略等）
- **Stacking 集成模型**：多模型融合预测
- **仿真系统**：蒙特卡洛模拟、投资组合优化
- **A 股模型对比测试**：4 个开源模型的滚动回测对比（新增）

## 新增内容（A 股测试）

| 内容 | 说明 |
|------|------|
| 📊 **4 模型对比测试** | `backtest/4_models_final.py` — abu / myhhub / go-stock / LSTM 对比 |
| 📈 **滚动回测** | `backtest/rolling_backtest.py` — Walk-Forward 验证 |
| 📐 **双维度测试** | `backtest/dual_dimension_test.py` — 短期+长期预测评估 |
| 📝 **实验报告** | `backtest/EXPERIMENT_REPORT.md` — 完整测试分析 |

## 目录结构

```
├── backtest/              # A 股 4 模型对比测试（新增）
├── deep-learning/         # 18 种深度学习模型
├── agent/                 # 23 种交易 Agent
├── stacking/              # 集成模型
├── simulation/            # 蒙特卡洛仿真
├── realtime-agent/        # 实时交易 Agent
├── stock-forecasting-js/  # TensorFlow.js 前端展示
├── free-agent/            # 自由 Agent
├── misc/                  # 数据分析与研究
├── dataset/               # 数据集
├── output/                # 预测结果图表
└── output-agent/          # Agent 交易结果图表
```

## 快速开始

```bash
# 克隆
git clone https://github.com/carl800-1/stock-prediction-lab.git
cd stock-prediction-lab

# 运行 A 股模型对比
cd backtest
pip install -r requirements.txt  # 安装依赖
python 4_models_final.py         # 运行 4 模型对比
python rolling_backtest.py       # 滚动回测
python dual_dimension_test.py    # 双维度测试
```

## 致谢

### 原始作者

本项目基于 **[Stock-Prediction-Models](https://github.com/huseinzol05/Stock-Prediction-Models)** 由 **Husein Zolkepli** 创作，感谢其杰出贡献！🙌

**原始仓库包含：**
- 30+ 机器学习和深度学习模型
- 23 种交易 Agent
- 蒙特卡洛仿真系统
- TensorFlow.js 前端可视化
- 集成模型与实时交易

### 新增内容

由 **carl800-1** 新增的 A 股 4 模型对比测试（`backtest/` 目录）。

## 许可证

Apache License 2.0（继承自原始项目）

> ⚠️ **免责声明**: 本项目仅供学习和研究目的，不构成任何投资建议。股市有风险，投资需谨慎。