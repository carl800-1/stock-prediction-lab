# Stock Prediction Lab

[简体中文](README.md) | English | [Bahasa Melayu](README.ms.md)

![GitHub Repo stars](https://img.shields.io/github/stars/carl800-1/stock-prediction-lab?style=for-the-badge)
![GitHub forks](https://img.shields.io/github/forks/carl800-1/stock-prediction-lab?style=for-the-badge)
![GitHub repo size](https://img.shields.io/github/repo-size/carl800-1/stock-prediction-lab?style=for-the-badge)
![Deep Learning](https://img.shields.io/badge/deeplearning-30--models-success?style=for-the-badge)
![Agent](https://img.shields.io/badge/agent-23--models-success?style=for-the-badge)
![A-Share Test](https://img.shields.io/badge/A--share%20test-4--models-blue?style=for-the-badge)

Forked from [huseinzol05/Stock-Prediction-Models](https://github.com/huseinzol05/Stock-Prediction-Models), with added A-share (Chinese stock market) 4-model walk-forward backtest comparison, while preserving all original ML/DL models, trading agents, and simulations.

**🙏 Special thanks to the original author Husein Zolkepli for his outstanding work!**

## Key Features

- 🧠 **18 Deep Learning Models** — LSTM, GRU, Transformer, Seq2Seq, VAE, etc.
- 🤖 **23 Trading Agents** — Q-Learning, Actor-Critic, Evolution Strategy, Curiosity-driven, etc.
- 📊 **4-Model A-Share Benchmark** — abu / myhhub / go-stock / LSTM rolling backtest
- 🎲 **Monte Carlo Simulations** — Simple MC, dynamic volatility, multivariate drift, portfolio optimization
- 🔗 **Stacking Ensembles** — Autoencoder + RNN + ARIMA + XGB multi-model fusion
- 🌐 **TensorFlow.js Frontend** — Run LSTM predictions in the browser

## A-Share Model Benchmark

| Module | Description |
|--------|-------------|
| 📊 **4-Model Comparison** | `backtest/4_models_final.py` — Unified framework comparing 4 models |
| 📈 **Rolling Backtest** | `backtest/rolling_backtest.py` — Walk-Forward validation, 6 rounds |
| 📐 **Dual-Dimension Evaluation** | `backtest/dual_dimension_test.py` — Short-term (5d) + Long-term (20d) MAPE |
| 📝 **Full Report** | `backtest/EXPERIMENT_REPORT.md` — Design, scoring, conclusions |

**Key finding**: abu (RF+GBDT ensemble) scored highest overall (84.4), while go-stock led in short-term prediction (MAPE 1.21%).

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

## Model List

### Deep Learning Models

| # | Model | File |
|---|-------|------|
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

### Trading Agents

Reinforcement learning agents in `agent/`: Turtle, Moving Average, Signal Rolling, Policy Gradient, Q-Learning (Double/Duel/Recurrent/Curiosity variants), Evolution Strategy, Actor-Critic, Neuro-Evolution, ABCD strategy, and more — 23 in total.

## Prediction Results

*Results from the original repository's tests, for reference only.*

### Deep Learning Model Predictions

| Model | Accuracy | Preview |
|-------|----------|---------|
| LSTM | 95.69% | ![LSTM](output/lstm.png) |
| LSTM Seq2Seq VAE | 95.42% | ![LSTM Seq2Seq VAE](output/lstm-seq2seq-vae.png) |
| Dilated-CNN Seq2Seq | **95.86%** | ![Dilated-CNN](output/dilated-cnn-seq2seq.png) |
| Attention-is-all-you-Need | 94.25% | ![Attention](output/attention-is-all-you-need.png) |
| GRU | 94.63% | ![GRU](output/gru.png) |
| CNN Seq2Seq | 90.74% | ![CNN](output/cnn-seq2seq.png) |

Training: from start timestamp to last 30 days. Testing: last 30 days. Repeated 10 times, averaged.

### Trading Agent Performance

| Agent | Strategy | Preview |
|-------|----------|---------|
| Turtle Trading | Channel breakout | ![Turtle](output-agent/turtle-agent.png) |
| Moving Average | MA crossover | ![MA](output-agent/moving-average-agent.png) |
| Evolution Strategy | Evolutionary optimization | ![ES](output-agent/evolution-strategy.png) |
| Actor-Critic | Policy gradient | ![AC](output-agent/actor-critic.png) |
| Q-Learning | Reinforcement learning | ![Q-Learning](output-agent/q-learning-agent.png) |
| Neuro-Evolution | Neural evolution | ![Neuro-Evolution](output-agent/neuro-evolution.png) |

> Each agent buys or sells 1 unit per transaction.

### Analysis & Simulation

| Analysis | Preview |
|----------|---------|
| Outlier detection (K-Means/SVM/Gaussian) | ![Outliers](misc/outliers.png) |
| Overbought/Oversold analysis | ![Overbought](misc/overbought-oversold.png) |
| Stock selection analysis | ![Which Stock](misc/which-stock.png) |
| Simple Monte Carlo | ![Monte Carlo](simulation/monte-carlo-simple.png) |
| Portfolio optimization | ![Portfolio](simulation/portfolio-optimization.png) |

## Related Projects

- [huseinzol05/Stock-Prediction-Models](https://github.com/huseinzol05/Stock-Prediction-Models) — Original repository

## Disclaimer

- This software is for educational and research purposes only. It does not constitute financial advice.
- It must not be used for commercial purposes or illegal activities. All responsibility rests with the user.
- Stock market investment carries risks.

## Contributors

<a href="https://github.com/carl800-1/stock-prediction-lab/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=carl800-1/stock-prediction-lab" />
</a>