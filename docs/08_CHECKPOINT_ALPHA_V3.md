# Checkpoint — `src/lab/` 3 Sütunlu Araştırma ve `alpha_v3` Bulguları

**Tarih:** 20 Aralık 2026  
**Durum:** Açık araştırma checkpoint'i (model dondurulmadı; geliştirmeye devam edilecek).  
**Eski kilitli protokoller korundu:** `artifacts/final/`, `configs/final_evaluation_v1.json`, `configs/target_ranking_confirmation_v1.json` değiştirilmedi.

---

## 1. Veri, Evren ve İzolasyon Sözleşmesi

- **Evren:** S&P 500 geçmiş üyeliğinden seçilen **291 sabit şirket** (CIK kimlikli; sağkalım yanlılığı mevcut).
- **Panel:** `data/processed/panel_full.parquet` (`2012–2025`, `165` tahmin tarihi, `48.015` şirket-tarih satırı, 21 XNYS seanslık ızgara).
- **Günlük fiyatlar:** `data/interim/prices_full.parquet` (`2009–2025`, `1.243.692` satır; `close`, `adj_close`, `raw_price`, `stock_splits`). **Eksik:** `Open`, `High`, `Low`, `Volume`.
- **SEC 8-K önbelleği:** `data/raw/sec/submissions_CIK*.json` (`291/291` eşleşme; `filings.recent` kapsamı Fold 1 `%50.3`, Fold 2 `%75.4`, Fold 3 `%91.0`).
- **Nedensellik / Sızıntı kuralları:**
  - Tüm teknik indikatörler ve günlük 60 seanslık fiyat dizileri **`t - 1` kapanışına kadar** (`shift(1)` / `searchsorted(..., side="left")`).
  - SEC 8-K olayları **`filingDate < t`**.
  - Makro (FRED/ALFRED + Stooq/GLD) sadece tahmin tarihinde yayımlanmış sürümler.
  - Walk-forward split: **3 genişleyen geliştirme fold'u** (`2017–2018`, `2019–2020`, `2021–2022`), `purge + embargo = horizon + 5` iş günü (`63g` ufukta fiilen `84–87` iş günü).
  - Tüm lab bütünlük testleri (`tests/test_lab.py`): **6/6 geçti** (nedensellik, 21g takvim hizalama, purge/embargo, 2023 kesimi, shadow SHA-256 kilidi, 8-K nedenselliği).

---

## 2. Kurulan Modüller (`src/lab/`)

| Dosya | Görevi |
| :--- | :--- |
| `src/lab/features.py` | Tak-çıkar özellik blokları (`fundamental`, `technical` [SMA20/50/200, EMA20/50/63, RSI14, MACD, BB %B, mom_12_1, vol, drawdown, cs_z], `macro`, `interactions`, `news_company`) ve `21g/63g` hedefler. |
| `src/lab/events_8k.py` | `SEC 8-K` olay yoğunluğu, ani patlama (`shock_21_126`), son olay yaşı ve Item kodları (`2.02`, `1.01`, `2.01`, `5.02`, `4.02`, `8.01`, `7.01`, `2.05`). |
| `src/lab/runner.py` | İzole walk-forward koşucu, otomatik plasebo sızıntı testi, `20 bps` L/S portföy, `trials.jsonl` deneme sayacı. |
| `src/lab/__main__.py` | CLI: `ablation`, `run`, `leaderboard`, `shadow-list`, `predict-date`. |
| `src/lab/shadow.py` | SHA-256 kilitli, üzerine yazılamaz ileriye dönük tahmin kaydedicisi. |
| `src/lab/experiments_v2.py` | Fold-içi feature selection (`top-16/24`), `XGBRanker` (`rank:pairwise`) ve uzman topluluğu (`blend`). |
| `src/lab/sequential.py` | Seyrek `seq_len=6` (21g aralıklı ~6 aylık kesit) `RNN / GRU / LSTM` benchmark'ı. |
| `src/lab/daily_seq.py` | Gerçek **günlük 60 seanslık (`t-60..t-1`)** fiyat dizisi + opsiyonel `Macro` / `Fundamental+Macro` füzyonlu `RNN / GRU / LSTM`. |
| `src/lab/alpha_v3.py` | Risk/sektör faktörleri (`beta 63/126g`, `idio ret/vol`, `downside vol`, `skewness`, `52w low dist`, `sector-relative mom/vol/RSI`), dayanıklı hedefler (`date_centered`, `date_sector_centered`, `vol_scaled`, `date_rank`) ve hibrit topluluklar. |
| `src/lab/holdout_eval_v1.py` | `v2` şampiyonu için kilitli `2023–2025` değerlendirme. |
| `src/lab/verify_alpha_v3.py` | `alpha_v3` için kilitli `2023–2025` doğrulama. |

---

## 3. Kronolojik Deney Özeti (2017–2022 Dev, 69 Tarih, 20.079 Satır)

### A. İlk 3 Sütunlu Ablation (4 deney × 8 kol = 32 koşu, hepsi plasebodan geçti)
- `M` (Makro tek başına) = **`0.00000` Rank IC** (her 4 deneyde de).
- **`T+M`** her 4 deneyde de 1. sırada:
  - `XGB 21g`: **`+0.0439`** (`ICIR 0.285`, `+%30.95` L/S, `Sharpe +0.49`)
  - `XGB 63g`: **`+0.0343`** (`ICIR 0.216`, `+%34.95` L/S, `Sharpe +0.54`)
  - `LGB 63g` (`SMA` öncesi): **`+0.0309`** (`+%47.97` L/S, `Sharpe +0.51`)
  - `LGB 63g` (`SMA20/50/200` sonrası): **`+0.0411`** (`ICIR 0.274`, **`Sharpe +0.63`**, `Max DD −%4.58`)
  - `RF 63g`: **`+0.0216`** (`+%35.45` L/S, `Sharpe +0.46`)
- **`F+T+M+IX`** tüm 63g modellerde 2. sırada (`XGB +0.0310`, `LGB +0.0301`, `RF +0.0130`).

### B. Feature Selection, Blend ve Pairwise Ranker (`experiments_v2.py`)
- **`Blend 70% T+M + 30% F+M`**: `+0.0367` Rank IC, `ICIR 0.247`, `+%47.22` L/S Net (dev şampiyonu).
- **`Blend 50% T+M(MSE) + 50% T+M(Rank)`**: `+0.0349` Rank IC, `+%43.27` L/S Net, `Fold 3: +0.0416`.
- Sert feature selection ağaçlarda Rank IC'yi düşürdü (`T+M 33→16: +0.0216`, `F+T+M+IX 83→24: +0.0242`), **ama sıralı sinir ağlarında (`GRU/LSTM/RNN`) ciddi şekilde iyileştirdi**.
- `XGBRanker`: `T+M`'de iyi (`Fold 3: +0.0522`), yüksek boyutlu `F+T+M+IX` (83 özellik)'te çöktü (`−0.0103`).

### C. `SEC 8-K` Şirket Bazlı Olay Bloğu (`benchmark_8k.py`)
- `ICIR` **4 çiftin 4'ünde yükseldi** (`XGB T+M: 0.222 → 0.310`, `Blend: 0.254 → 0.279`).
- `Blend 70/30 + 8-K` dev'de `+%57.09` L/S Net (`+0.58` Sharpe).
- **Uyarı:** Kapsamın yüksek olduğu `Fold 2–3`'te 4 çiftin 4'ünde de Rank IC hafif düştü; `Fold 1` kazancı kısmen `ev_8k_covered` aktivite/büyüklük vekilinden geliyor olabilir.

### D. Seyrek Kesit (`seq_len=6`) vs Gerçek Günlük 60 Seans (`seq_len=60`)
- `LSTM`: `+0.0082` (6 kesit) → `+0.0253` (60g fiyat) → **`+0.0413`** (60g + Makro, `+%53.32` L/S Net).
- `GRU`: `−0.0052` (6 kesit) → `+0.0106` (60g fiyat) → `+0.0157` (60g + Temel + Makro) → **`+0.0236`** (`alpha_v3`, `date_rank`, `Fold 1: +0.0405`).
- `RNN`: `+0.0028` → `−0.0347` (60 günde vanishing gradient; net hiyerarşi **`RNN << GRU << LSTM`**).

### E. `alpha_v3` Dev Sonuçları (Öne Çıkanlar)
- **`LGB T+M+Alpha (vol_scaled)`**: **`+0.0484` Rank IC**, `ICIR 0.247`, **`3/3` pozitif fold** (`+0.0041`, `+0.0884`, `+0.0533`).
- **`HYBRID 1: LGB(r)+XGB(r)+LSTM(r)`**: `+0.0459` Rank IC, **`+%66.63` L/S Net**, `Sharpe +0.49`, `Max DD −%8.54`.
- **`HYBRID 3: Tree(ALL+TMA)+LSTM+GRU`**: `+0.0463` Rank IC, `+%54.38` L/S Net.
- **Modeller arası tahmin korelasyonu (`alpha_v3_corr.csv`):**
  - `LGB ↔ XGB`: **`0.894`**
  - `LGB ↔ LSTM (60g)`: **`0.209`**
  - `XGB ↔ LSTM (60g)`: **`0.164`**
  - `LGB ↔ GRU (60g+F+M)`: **`0.145`**
  - `LSTM ↔ GRU`: **`0.147`**

---

## 4. `2023–2025` Doğrulama Sonuçları (`33` tarih, `9.603` satır, `87` iş günü boşluk)

> **Şeffaflık notu:** `2023–2025` dönemine daha önce pilot Ridge testi, `lab_holdout_2023_2025_v1` ve `alpha_v3_verify_2023_2025` ile bakılmıştır. Bu nedenle bu sayılar "nihai dokunulmamış kanıt" değil, güçlü bir **geriye dönük dış örneklem kontrolü** olarak yorumlanmalıdır.

### İlk `v2` Holdout (`artifacts/lab/holdout_2023_2025_v1/report.json`)
- `50% T+M(MSE) + 50% T+M(Rank)`: **`+0.0483` Rank IC**, `ICIR 0.329`, **`+%12.85` L/S**, `Sharpe +0.49`, `Max DD −%5.51`.
- `T+M (XGB MSE)`: `+0.0376`, `+%6.33` L/S.
- `Blend 70% T+M + 30% F+M`: `+0.0273`, `+%1.25` L/S.
- `F+M (XGB MSE)`: `−0.0003`, `−%7.02` L/S.

### `alpha_v3` Doğrulama (`artifacts/lab/alpha_v3_verify_2023_2025/report.json`)
| Model | Rank IC | %95 CI (blok) | ICIR | Poz. Yıl | L/S Net | Sharpe | Max DD | `2023` | `2024` | `2025` |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`LSTM 60g+M (date_rank)`** | **`+0.0609`** | `[−0.0106, +0.1374]` | **`0.350`** | `2/3` | **`+%11.82`** | **`+0.47`** | `−%7.22` | `−0.0171` | `+0.0537` | **`+0.1744`** |
| `HYBRID 1: LGB(r)+XGB(r)+LSTM(r)` | `+0.0402` | `[−0.0249, +0.1125]` | `0.227` | `2/3` | `+%4.43` | `+0.20` | `−%7.88` | `−0.0419` | `+0.0479` | `+0.1394` |
| `XGB T+M+Alpha (date_rank)` | `+0.0368` | `[−0.0181, +0.0956]` | `0.233` | `2/3` | `+%2.77` | `+0.14` | `−%5.31` | `−0.0201` | `+0.0470` | `+0.0992` |
| **`LGB ALL+Alpha (date_rank)`** | **`+0.0358`** | `[−0.0200, +0.0944]` | `0.244` | **`3/3`** | `−%1.51` | `−0.07` | `−%8.29` | **`+0.0084`** | `+0.0343` | `+0.0742` |
| **`GRU 60g+F+M (date_rank)`** | **`+0.0287`** | `[−0.0102, +0.0670]` | **`0.278`** | **`3/3`** | **`+%3.07`** | `+0.19` | **`−%4.58`** | **`+0.0334`** | **`+0.0290`** | **`+0.0220`** |
| `LGB T+M+Alpha (vol_scaled)` | `+0.0257` | `[−0.0361, +0.0938]` | `0.147` | `2/3` | `+%1.96` | `+0.09` | `−%10.07` | `−0.0580` | `+0.0241` | `+0.1395` |
| *Baseline: Valuation* | `−0.0122` | `[−0.0615, +0.0312]` | `−0.108` | `1/3` | `−%1.18` | `−0.10` | `−%3.47` | `−0.0307` | `+0.0100` | `−0.0171` |
| *Baseline: Momentum (63g)* | `−0.0299` | `[−0.0722, +0.0109]` | `−0.196` | `0/3` | `−%8.98` | `−0.35` | `−%16.19` | `−0.0424` | `−0.0290` | `−0.0147` |

---

## 5. Açık Eksikler ve İleriye Dönük Araştırma Fikirleri

1. **Gerçek `OHLCV` (`Open, High, Low, Volume`):** Şu an sadece `Close/Adj Close` var. Hacim/ATR/OBV/intraday aralık günlük 60 seanslık `LSTM/GRU` dizisine büyük güç katabilir.
2. **Genel Piyasa Haber/Belirsizlik (`news_macro`):** FRED `USEPUINDXD` (günlük ekonomik politika belirsizliği).
3. **Şirket Bazlı Haber / Duygu (`news_company`):** `SEC 8-K` eski arşiv JSON'larının tamamlanması + canlı `shadow` modda günlük başlık + lokal `FinBERT`.
4. **Sıralı mimari derinleştirme:** `1D-CNN + LSTM`, `BiGRU`, `Transformer/PatchTST`, `seq_len=60/120`, **kayıp fonksiyonu olarak doğrudan Spearman/Pearson veya ListNet ranking loss**, **erken durdurma + Cosine LR**.
5. **Temel veri (`F`) iyileştirme:** Anlık oranlar yerine `QoQ/YoY` büyüme ivmesi ve kazanç sürprizi; finansal/banka sektörleri için ayrı maskeleme veya sektör-bazlı model.
6. **Portföy & Risk katmanı:** Eşit ağırlıklı ham decile L/S yerine **volatilite-ters ağırlıklandırma, sektör nötrleştirme, dinamik turnover/maliyet kontrolü**.
7. **İstatistiksel güvenilirlik:** Daha uzun dokunulmamış dönem / **canlı `shadow` takip** (çünkü 33 tarihte `%95 CI` hâlâ sıfıra yakın) + **çoklu deneme düzeltmesi (DSR / PBO)**.
