# 📈 Stock Prediction Lab

> **本项目源自 [huseinzol05/Stock-Prediction-Models](https://github.com/huseinzol05/Stock-Prediction-Models)**
>
> **This project is derived from [huseinzol05/Stock-Prediction-Models](https://github.com/huseinzol05/Stock-Prediction-Models)**
>
> **Terima kasih kepada [Husein Zolkepli](https://github.com/huseinzol05) atas karya asli yang luar biasa! 🙏**
>
> 衷心感谢原作者 **Husein Zolkepli** 的杰出工作！原始仓库包含了丰富的机器学习和深度学习股票预测模型、交易 Agent 及仿真系统，是本项目的基础。

---

<p align="center">
  <a href="#readme">
    <img alt="logo" width="50%" src="output/evolution-strategy.png">
  </a>
</p>
<p align="center">
  <a href="https://github.com/huseinzol05/Stock-Prediction-Models/blob/master/LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-Apache--License--2.0-yellow.svg"></a>
  <a href="#"><img src="https://img.shields.io/badge/deeplearning-30--models-success.svg"></a>
  <a href="#"><img src="https://img.shields.io/badge/agent-23--models-success.svg"></a>
  <a href="#"><img src="https://img.shields.io/badge/A%E8%82%A1%E6%B5%8B%E8%AF%95-4--models-blue.svg"></a>
</p>

---

<!-- ====== 中文版本 ====== -->

# 🇨🇳 中文说明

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

## 许可证

本项目遵循 Apache License 2.0（继承自原始项目）。

---

<!-- ====== English Version ====== -->

# 🇬🇧 English

## Overview

**Stock Prediction Lab** is a comprehensive stock forecasting research project, covering:

- **ML/DL Prediction Models**: 18 models including LSTM, GRU, Transformer, etc.
- **Trading Agents**: 23 reinforcement learning trading strategies (Q-Learning, Actor-Critic, Evolutionary Strategies, etc.)
- **Stacking Ensembles**: Multi-model fusion predictions
- **Simulations**: Monte Carlo simulations, portfolio optimization
- **A-Share Model Benchmark**: Walk-forward backtest comparing 4 open-source models against A-share (Chinese stock market) data (newly added)

## New: A-Share Model Benchmark

| Component | Description |
|-----------|-------------|
| 📊 **4-Model Comparison** | `backtest/4_models_final.py` — abu / myhhub / go-stock / LSTM |
| 📈 **Rolling Backtest** | `backtest/rolling_backtest.py` — Walk-Forward validation |
| 📐 **Dual-Dimension Test** | `backtest/dual_dimension_test.py` — Short-term + long-term evaluation |
| 📝 **Experiment Report** | `backtest/EXPERIMENT_REPORT.md` — Full analysis & findings |

## Directory Structure

```
├── backtest/              # A-share 4-model benchmark (new)
├── deep-learning/         # 18 deep learning models
├── agent/                 # 23 trading agents
├── stacking/              # Ensemble stacking models
├── simulation/            # Monte Carlo simulations
├── realtime-agent/        # Real-time trading agents
├── stock-forecasting-js/  # TensorFlow.js frontend
├── free-agent/            # Free agents
├── misc/                  # Data analysis & research
├── dataset/               # Stock datasets
├── output/                # Prediction result charts
└── output-agent/          # Agent trading result charts
```

## Quick Start

```bash
# Clone
git clone https://github.com/carl800-1/stock-prediction-lab.git
cd stock-prediction-lab

# Run A-share model benchmark
cd backtest
pip install -r requirements.txt
python 4_models_final.py
python rolling_backtest.py
python dual_dimension_test.py
```

## License

Apache License 2.0 (inherited from the original project).

---

<!-- ====== 原创作者致谢 / Credits ====== -->

# 🙏 致谢 / Credits / Penghargaan

### 原始作者 / Original Author / Pengarang Asli

本项目基于 **[Stock-Prediction-Models](https://github.com/huseinzol05/Stock-Prediction-Models)** 由 **[Husein Zolkepli](https://github.com/huseinzol05)** 创作，并在此致谢其杰出贡献。

This project is based on **[Stock-Prediction-Models](https://github.com/huseinzol05/Stock-Prediction-Models)** by **[Husein Zolkepli](https://github.com/huseinzol05)** — thank you for your outstanding work! 🙌

Projek ini berdasarkan **[Stock-Prediction-Models](https://github.com/huseinzol05/Stock-Prediction-Models)** oleh **[Husein Zolkepli](https://github.com/huseinzol05)** — terima kasih atas sumbangan yang luar biasa! 🙌

### 原始仓库包含 / The Original Repo Includes / Repositori Asal Termasuk

| English | 中文 | Bahasa Melayu |
|---------|------|---------------|
| 30+ ML/DL models | 30+ 机器/深度学习模型 | 30+ model ML/DL |
| 23 trading agents | 23 种交易 Agent | 23 ejen dagangan |
| Monte Carlo simulations | 蒙特卡洛仿真 | Simulasi Monte Carlo |
| TensorFlow.js frontend | 前端可视化 | Paparan hadapan JS |
| Stacking ensembles | 集成模型 | Model ensembel |
| Real-time trading | 实时交易 | Dagangan masa nyata |

### 新增内容 / Additions / Penambahan

由 **carl800-1** 新增的 A 股 4 模型对比测试（`backtest/` 目录）。

A-share 4-model benchmark comparison (`backtest/` directory) added by **carl800-1**.

---

> ⚠️ **免责声明 / Disclaimer**: 本项目仅供学习和研究目的，不构成任何投资建议。股市有风险，投资需谨慎。
>
> This project is for educational and research purposes only. It does not constitute financial advice. Stock market investment carries risks.