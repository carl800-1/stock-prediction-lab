# 📈 Stock Prediction Lab

> **Projek ini berdasarkan [huseinzol05/Stock-Prediction-Models](https://github.com/huseinzol05/Stock-Prediction-Models)**
>
> Terima kasih kepada pengarang asal **Husein Zolkepli** atas karya yang luar biasa! 🙏
>
> Repositori asal mengandungi pelbagai model pembelajaran mesin dan pembelajaran mendalam untuk ramalan saham, termasuk bot dagangan dan simulasi.

<p align="center">
  <a href="README.md">← Kembali ke pemilihan bahasa</a>
</p>

---

<p align="center">
  <a href="https://github.com/huseinzol05/Stock-Prediction-Models/blob/master/LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-Apache--License--2.0-yellow.svg"></a>
  <a href="#"><img src="https://img.shields.io/badge/deeplearning-30--models-success.svg"></a>
  <a href="#"><img src="https://img.shields.io/badge/agent-23--models-success.svg"></a>
  <a href="#"><img src="https://img.shields.io/badge/A-saham-4--models-blue.svg"></a>
</p>

---

## Gambaran Keseluruhan

**Stock Prediction Lab** adalah projek penyelidikan ramalan saham yang komprehensif, merangkumi:

- **Model Pembelajaran Mendalam**: 18 model termasuk LSTM, GRU, Transformer, dll.
- **Ejen Dagangan**: 23 strategi dagangan pembelajaran pengukuhan (Q-Learning, Actor-Critic, Strategi Evolusi, dll.)
- **Ensembel Stacking**: Ramalan gabungan pelbagai model
- **Simulasi**: Simulasi Monte Carlo, pengoptimuman portfolio
- **Ujian Model Saham A**: Perbandingan 4 model sumber terbuka dengan data pasaran saham China (baru ditambah)

## Baharu: Ujian Model Saham A

| Komponen | Penerangan |
|----------|------------|
| 📊 **Perbandingan 4 Model** | `backtest/4_models_final.py` — abu / myhhub / go-stock / LSTM |
| 📈 **Rolling Backtest** | `backtest/rolling_backtest.py` — Pengesahan Walk-Forward |
| 📐 **Ujian Dua Dimensi** | `backtest/dual_dimension_test.py` — Penilaian jangka pendek + panjang |
| 📝 **Laporan Eksperimen** | `backtest/EXPERIMENT_REPORT.md` — Analisis penuh |

## Struktur Direktori

```
├── backtest/              # Ujian model Saham A (baru)
├── deep-learning/         # 18 model pembelajaran mendalam
├── agent/                 # 23 ejen dagangan
├── stacking/              # Model ensembel
├── simulation/            # Simulasi Monte Carlo
├── realtime-agent/        # Ejen dagangan masa nyata
├── stock-forecasting-js/  # Paparan hadapan TensorFlow.js
├── free-agent/            # Ejen bebas
├── misc/                  # Analisis data & penyelidikan
├── dataset/               # Set data saham
├── output/                # Carta hasil ramalan
└── output-agent/          # Carta hasil dagangan ejen
```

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

## Penghargaan

### Pengarang Asal

Projek ini berdasarkan **[Stock-Prediction-Models](https://github.com/huseinzol05/Stock-Prediction-Models)** oleh **Husein Zolkepli** — terima kasih atas sumbangan yang luar biasa! 🙌

**Repositori asal termasuk:**
- 30+ model pembelajaran mesin dan pembelajaran mendalam
- 23 ejen dagangan dengan pelbagai algoritma RL
- Sistem simulasi Monte Carlo
- Paparan hadapan TensorFlow.js
- Ensembel stacking dan dagangan masa nyata

### Penambahan

Ujian perbandingan 4 model Saham A (direktori `backtest/`) ditambah oleh **carl800-1**.

## Lesen

Apache License 2.0 (diwarisi daripada projek asal)

> ⚠️ **Penafian**: Projek ini adalah untuk tujuan pendidikan dan penyelidikan sahaja. Ia tidak membentuk nasihat kewangan. Pelaburan pasaran saham membawa risiko.