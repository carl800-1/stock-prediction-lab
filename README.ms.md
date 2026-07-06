# Stock Prediction Lab

[简体中文](README.md) | [English](README.en.md) | Bahasa Melayu

![GitHub Repo stars](https://img.shields.io/github/stars/carl800-1/stock-prediction-lab?style=for-the-badge)
![GitHub forks](https://img.shields.io/github/forks/carl800-1/stock-prediction-lab?style=for-the-badge)
![GitHub repo size](https://img.shields.io/github/repo-size/carl800-1/stock-prediction-lab?style=for-the-badge)
![Deep Learning](https://img.shields.io/badge/deeplearning-30--models-success?style=for-the-badge)
![Agent](https://img.shields.io/badge/agent-23--models-success?style=for-the-badge)
![Ujian Saham A](https://img.shields.io/badge/Ujian%20Saham%20A-4--models-blue?style=for-the-badge)

Difork daripada [huseinzol05/Stock-Prediction-Models](https://github.com/huseinzol05/Stock-Prediction-Models), dengan penambahan ujian perbandingan 4 model untuk pasaran saham China (Saham A), sambil mengekalkan semua model ML/DL asal, ejen dagangan, dan simulasi.

**🙏 Terima kasih kepada pengarang asal Husein Zolkepli atas sumbangan yang luar biasa!**

## Ciri Utama

- 🧠 **18 Model Pembelajaran Mendalam** — LSTM, GRU, Transformer, Seq2Seq, VAE, dll.
- 🤖 **23 Ejen Dagangan** — Q-Learning, Actor-Critic, Strategi Evolusi, Curiosity-driven, dll.
- 📊 **Ujian 4 Model Saham A** — abu / myhhub / go-stock / LSTM rolling backtest
- 🎲 **Simulasi Monte Carlo** — MC mudah, turun naik dinamik, drift multivariat, pengoptimuman portfolio
- 🔗 **Ensembel Stacking** — Autoencoder + RNN + ARIMA + XGB gabungan pelbagai model
- 🌐 **TensorFlow.js Frontend** — Jalankan ramalan LSTM dalam pelayar web

## Ujian Model Saham A

| Modul | Penerangan |
|-------|------------|
| 📊 **Perbandingan 4 Model** | `backtest/4_models_final.py` — Rangka kerja seragam membandingkan 4 model |
| 📈 **Rolling Backtest** | `backtest/rolling_backtest.py` — Pengesahan Walk-Forward, 6 pusingan |
| 📐 **Penilaian Dua Dimensi** | `backtest/dual_dimension_test.py` — Jangka pendek (5h) + Jangka panjang (20h) MAPE |
| 📝 **Laporan Penuh** | `backtest/EXPERIMENT_REPORT.md` — Reka bentuk, pemarkahan, kesimpulan |

**Penemuan utama**: abu (RF+GBDT ensemble) mendapat skor tertinggi keseluruhan (84.4), manakala go-stock terbaik dalam ramalan jangka pendek (MAPE 1.21%).

## Mulakan Pantas

```bash
# Klon
git clone https://github.com/carl800-1/stock-prediction-lab.git
cd stock-prediction-lab

# Jalankan ujian model Saham A
cd backtest
pip install -r requirements.txt
python 4_models_final.py
python rolling_backtest.py
python dual_dimension_test.py
```

## Struktur Direktori

```
├── backtest/              # Ujian 4 model Saham A (baru)
├── deep-learning/         # 18 model pembelajaran mendalam
├── agent/                 # 23 ejen dagangan
├── stacking/              # Model ensembel stacking
├── simulation/            # Simulasi Monte Carlo
├── realtime-agent/        # Ejen dagangan masa nyata
├── stock-forecasting-js/  # TensorFlow.js frontend
├── free-agent/            # Ejen bebas
├── misc/                  # Analisis data & penyelidikan
├── dataset/               # Set data saham
├── output/                # Carta hasil ramalan
└── output-agent/          # Carta hasil dagangan ejen
```

## Senarai Model

### Model Pembelajaran Mendalam

| # | Model | Fail |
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

### Ejen Dagangan

Ejen pembelajaran pengukuhan dalam `agent/`: Turtle, Moving Average, Signal Rolling, Policy Gradient, Q-Learning (varian Double/Duel/Recurrent/Curiosity), Evolution Strategy, Actor-Critic, Neuro-Evolution, strategi ABCD, dan banyak lagi — 23 jumlah keseluruhan.

## Keputusan Ramalan

*Keputusan daripada ujian repositori asal, untuk rujukan sahaja.*

### Ramalan Model Pembelajaran Mendalam

| Model | Ketepatan | Pratonton |
|-------|-----------|-----------|
| LSTM | 95.69% | ![LSTM](output/lstm.png) |
| LSTM Seq2Seq VAE | 95.42% | ![LSTM Seq2Seq VAE](output/lstm-seq2seq-vae.png) |
| Dilated-CNN Seq2Seq | **95.86%** | ![Dilated-CNN](output/dilated-cnn-seq2seq.png) |
| Attention-is-all-you-Need | 94.25% | ![Attention](output/attention-is-all-you-need.png) |
| GRU | 94.63% | ![GRU](output/gru.png) |
| CNN Seq2Seq | 90.74% | ![CNN](output/cnn-seq2seq.png) |

Latihan: dari cap masa mula hingga 30 hari terakhir. Ujian: 30 hari terakhir. Diulang 10 kali, purata.

### Prestasi Ejen Dagangan

| Ejen | Strategi | Pratonton |
|------|----------|-----------|
| Turtle Trading | Penembusan saluran | ![Turtle](output-agent/turtle-agent.png) |
| Moving Average | Persilangan MA | ![MA](output-agent/moving-average-agent.png) |
| Evolution Strategy | Pengoptimuman evolusi | ![ES](output-agent/evolution-strategy.png) |
| Actor-Critic | Kecerunan dasar | ![AC](output-agent/actor-critic.png) |
| Q-Learning | Pembelajaran pengukuhan | ![Q-Learning](output-agent/q-learning-agent.png) |
| Neuro-Evolution | Evolusi saraf | ![Neuro-Evolution](output-agent/neuro-evolution.png) |

> Setiap ejen membeli atau menjual 1 unit setiap transaksi.

### Analisis & Simulasi

| Analisis | Pratonton |
|----------|-----------|
| Pengesanan outlier (K-Means/SVM/Gaussian) | ![Outliers](misc/outliers.png) |
| Analisis terlebih beli/terlebih jual | ![Overbought](misc/overbought-oversold.png) |
| Analisis pemilihan saham | ![Which Stock](misc/which-stock.png) |
| Simulasi Monte Carlo ringkas | ![Monte Carlo](simulation/monte-carlo-simple.png) |
| Pengoptimuman portfolio | ![Portfolio](simulation/portfolio-optimization.png) |

## Projek Berkaitan

- [huseinzol05/Stock-Prediction-Models](https://github.com/huseinzol05/Stock-Prediction-Models) — Repositori asal

## Penafian

- Perisian ini adalah untuk tujuan pendidikan dan penyelidikan sahaja. Ia tidak membentuk nasihat kewangan.
- Ia tidak boleh digunakan untuk tujuan komersial atau aktiviti haram. Segala tanggungjawab terletak pada pengguna.
- Pelaburan pasaran saham membawa risiko.

## Penyumbang

<a href="https://github.com/carl800-1/stock-prediction-lab/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=carl800-1/stock-prediction-lab" />
</a>