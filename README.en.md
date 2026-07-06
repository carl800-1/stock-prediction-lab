# 📈 Stock Prediction Lab

> **This project is derived from [huseinzol05/Stock-Prediction-Models](https://github.com/huseinzol05/Stock-Prediction-Models)**
>
> Special thanks to the original author **Husein Zolkepli** for his outstanding work! 🙏
>
> The original repository contains a rich collection of machine learning and deep learning models for stock forecasting, including trading bots and simulations.

<p align="center">
  <a href="README.md">← Back to language selection</a>
</p>

---

<p align="center">
  <a href="https://github.com/huseinzol05/Stock-Prediction-Models/blob/master/LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-Apache--License--2.0-yellow.svg"></a>
  <a href="#"><img src="https://img.shields.io/badge/deeplearning-30--models-success.svg"></a>
  <a href="#"><img src="https://img.shields.io/badge/agent-23--models-success.svg"></a>
  <a href="#"><img src="https://img.shields.io/badge/A-share-4--models-blue.svg"></a>
</p>

---

## Overview

**Stock Prediction Lab** is a comprehensive stock forecasting research project, covering:

- **ML/DL Prediction Models**: 18 models including LSTM, GRU, Transformer, etc.
- **Trading Agents**: 23 reinforcement learning trading strategies (Q-Learning, Actor-Critic, Evolutionary Strategies, etc.)
- **Stacking Ensembles**: Multi-model fusion predictions
- **Simulations**: Monte Carlo simulations, portfolio optimization
- **A-Share Model Benchmark**: Walk-forward backtest comparing 4 open-source models against Chinese stock market data (newly added)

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
├── dataset/               # Datasets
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

## Credits

### Original Author

This project is based on **[Stock-Prediction-Models](https://github.com/huseinzol05/Stock-Prediction-Models)** by **Husein Zolkepli** — thank you for your outstanding work! 🙌

**The original repository includes:**
- 30+ ML/DL models for stock forecasting
- 23 trading agents with various RL algorithms
- Monte Carlo simulation systems
- TensorFlow.js frontend visualization
- Stacking ensembles and real-time trading

### Additions

A-share 4-model benchmark comparison (`backtest/` directory) added by **carl800-1**.

## License

Apache License 2.0 (inherited from the original project)

> ⚠️ **Disclaimer**: This project is for educational and research purposes only. It does not constitute financial advice. Stock market investment carries risks.