# Stock Prediction Lab

简体中文 | [English](README.en.md) | [Bahasa Melayu](README.ms.md)

![GitHub Repo stars](https://img.shields.io/github/stars/carl800-1/stock-prediction-lab?style=for-the-badge)
![GitHub forks](https://img.shields.io/github/forks/carl800-1/stock-prediction-lab?style=for-the-badge)
![GitHub repo size](https://img.shields.io/github/repo-size/carl800-1/stock-prediction-lab?style=for-the-badge)
![Deep Learning](https://img.shields.io/badge/deeplearning-30--models-success?style=for-the-badge)
![Agent](https://img.shields.io/badge/agent-23--models-success?style=for-the-badge)
![A 股测试](https://img.shields.io/badge/A%E8%82%A1%E6%B5%8B%E8%AF%95-4--models-blue?style=for-the-badge)

基于 [huseinzol05/Stock-Prediction-Models](https://github.com/huseinzol05/Stock-Prediction-Models) 进行改造，新增 A 股 4 模型滚动回测对比实验，同时保留原仓库全部机器学习/深度学习模型、交易 Agent 及仿真系统。

**🙏 衷心感谢原作者 Husein Zolkepli 的杰出贡献！**

## 主要特性

- 🧠 **18 种深度学习模型** — LSTM、GRU、Transformer、Seq2Seq、VAE 等
- 🤖 **23 种交易 Agent** — Q-Learning、Actor-Critic、进化策略、好奇心驱动等
- 📊 **4 模型 A 股对比测试** — abu / myhhub / go-stock / LSTM 滚动回测
- 🎲 **蒙特卡洛仿真** — 简单 MC、动态波动率、多变量漂移、投资组合优化
- 🔗 **Stacking 集成** — 自编码器 + RNN + ARIMA + XGB 等多模型融合
- 🌐 **TensorFlow.js 前端** — 浏览器中运行 LSTM 预测

## A 股模型对比测试

| 模块 | 说明 |
|------|------|
| 📊 **4 模型对比** | `backtest/4_models_final.py` — 统一框架对比 4 个模型 |
| 📈 **滚动回测** | `backtest/rolling_backtest.py` — Walk-Forward 验证，6 轮迭代 |
| 📐 **双维度评估** | `backtest/dual_dimension_test.py` — 短期(5天) + 长期(20天) MAPE |
| 📝 **完整报告** | `backtest/EXPERIMENT_REPORT.md` — 实验设计、评分公式、结论 |

**核心结论**：abu（RF+GBDT 集成）综合评分最高（84.4 分），短期预测 go-stock 最强（MAPE 1.21%）。

## 快速开始

```bash
# 克隆
git clone https://github.com/carl800-1/stock-prediction-lab.git
cd stock-prediction-lab

# 运行 A 股模型对比
cd backtest
pip install -r requirements.txt
python 4_models_final.py         # 4 模型对比
python rolling_backtest.py       # 滚动回测
python dual_dimension_test.py    # 双维度测试
```

## 目录结构

```
├── backtest/              # A 股 4 模型对比测试（新增）
├── deep-learning/         # 18 种深度学习模型
├── agent/                 # 23 种交易 Agent
├── stacking/              # 集成模型
├── simulation/            # 蒙特卡洛仿真
├── realtime-agent/        # 实时交易 Agent
├── stock-forecasting-js/  # TensorFlow.js 前端
├── free-agent/            # 自由 Agent
├── misc/                  # 数据分析与研究
├── dataset/               # 数据集
├── output/                # 预测结果图表
└── output-agent/          # Agent 交易结果图表
```

## 模型清单

### 深度学习模型

| # | 模型 | 文件 |
|---|------|------|
| 1 | LSTM | `deep-learning/1.lstm.ipynb` |
| 2 | LSTM Bidirectional | `deep-learning/2.bidirectional-lstm.ipynb` |
| 3 | LSTM 2-Path | `deep-learning/3.lstm-2path.ipynb` |
| 4 | GRU | `deep-learning/4.gru.ipynb` |
| 5 | GRU Bidirectional | `deep-learning/5.bidirectional-gru.ipynb` |
| 6 | GRU 2-Path | `deep-learning/6.gru-2path.ipynb` |
| 7 | Vanilla | `deep-learning/7.vanilla.ipynb` |
| 8 | Vanilla Bidirectional | `deep-learning/8.bidirectional-vanilla.ipynb` |
| 9 | Vanilla 2-Path | `deep-learning/9.vanilla-2path.ipynb` |
| 10 | LSTM Seq2Seq | `deep-learning/10.lstm-seq2seq.ipynb` |
| 11 | LSTM Bidirectional Seq2Seq | `deep-learning/11.bidirectional-lstm-seq2seq.ipynb` |
| 12 | LSTM Seq2Seq VAE | `deep-learning/12.lstm-seq2seq-vae.ipynb` |
| 13 | GRU Seq2Seq | `deep-learning/13.gru-seq2seq.ipynb` |
| 14 | GRU Bidirectional Seq2Seq | `deep-learning/14.bidirectional-gru-seq2seq.ipynb` |
| 15 | GRU Seq2Seq VAE | `deep-learning/15.gru-seq2seq-vae.ipynb` |
| 16 | Attention-is-all-you-Need | `deep-learning/16.attention-is-all-you-need.ipynb` |
| 17 | CNN Seq2Seq | `deep-learning/17.cnn-seq2seq.ipynb` |
| 18 | Dilated-CNN Seq2Seq | `deep-learning/18.dilated-cnn-seq2seq.ipynb` |

### 交易 Agent

强化学习 Agent（`agent/` 目录）：Turtle、移动平均、信号滚动、Policy Gradient、Q-Learning（含 Double/Duel/Recurrent/Curiosity 变体）、Evolution Strategy、Actor-Critic、Neuro-Evolution、ABCD 策略等 23 种。

## 预测结果示例

*以下结果来自原始仓库的测试，供参考。*

### 深度学习模型预测

| 模型 | 准确率 | 示例 |
|------|--------|------|
| LSTM | 95.69% | ![LSTM](output/lstm.png) |
| LSTM Seq2Seq VAE | 95.42% | ![LSTM Seq2Seq VAE](output/lstm-seq2seq-vae.png) |
| Dilated-CNN Seq2Seq | **95.86%** | ![Dilated-CNN](output/dilated-cnn-seq2seq.png) |
| Attention-is-all-you-Need | 94.25% | ![Attention](output/attention-is-all-you-need.png) |
| GRU | 94.63% | ![GRU](output/gru.png) |
| CNN Seq2Seq | 90.74% | ![CNN](output/cnn-seq2seq.png) |

训练集使用起始时间戳至最后 30 天数据，测试集使用最后 30 天数据，重复实验 10 次取平均。

### 交易 Agent 表现

| Agent | 策略 | 示例 |
|-------|------|------|
| Turtle Trading | 通道突破 | ![Turtle](output-agent/turtle-agent.png) |
| Moving Average | 均线交叉 | ![MA](output-agent/moving-average-agent.png) |
| Evolution Strategy | 进化策略 | ![ES](output-agent/evolution-strategy.png) |
| Actor-Critic | 策略梯度 | ![AC](output-agent/actor-critic.png) |
| Q-Learning | 强化学习 | ![Q-Learning](output-agent/q-learning-agent.png) |
| Neuro-Evolution | 神经进化 | ![Neuro-Evolution](output-agent/neuro-evolution.png) |

> 每个 Agent 每次交易仅买卖 1 单位。

### 分析与仿真

| 分析 | 示例 |
|------|------|
| 异常检测（K-Means/SVM/Gaussian） | ![Outliers](misc/outliers.png) |
| 超买超卖分析 | ![Overbought](misc/overbought-oversold.png) |
| 选股分析 | ![Which Stock](misc/which-stock.png) |
| 蒙特卡洛简单模拟 | ![Monte Carlo](simulation/monte-carlo-simple.png) |
| 投资组合优化 | ![Portfolio](simulation/portfolio-optimization.png) |

## 相关项目

- [huseinzol05/Stock-Prediction-Models](https://github.com/huseinzol05/Stock-Prediction-Models) — 原始仓库

## 免责申明

- 本软件仅供学习和研究目的，不构成任何投资建议。
- 任何人不得将本软件用于商业用途或违法犯罪活动，一切责任由使用者承担。
- 股市有风险，投资需谨慎。

## 贡献者

<a href="https://github.com/carl800-1/stock-prediction-lab/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=carl800-1/stock-prediction-lab" />
</a>