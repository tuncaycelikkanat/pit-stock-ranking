# Dış AI Araştırma İstişaresi Promptu (`alpha_v3` Checkpoint)

Aşağıdaki metni kopyalayıp doğrudan başka bir yapay zekâya yapıştırabilirsin.

---

```markdown
Sen deneyimli bir nicel finans araştırmacısı ve makine öğrenmesi mimarısın. ABD hisse senetlerinde **noktasal zamanlı (point-in-time / PIT)** çok-faktörlü kesitsel sıralama ve getiri tahmini üzerine geliştirdiğimiz projeyi eleştirel biçimde değerlendirmeni ve bizi bir üst seviyeye taşıyacak **somut, sızdırmasız (leak-free), yüksek etkili sonraki adımları** önermeni istiyorum.

## 1. Problem ve Veri Altyapısı
- **Evren:** S&P 500 geçmiş üyeliğinden seçilmiş 291 sabit şirket (CIK bazlı; sağkalım yanlılığı mevcut ve kayıtlı).
- **Tahmin ızgarası:** Ortak XNYS borsa takviminde her 21 işlem seansında bir tahmin.
- **Birincil hedef:** Önümüzdeki 63 işlem seanslık (~3 ay) toplam log getiri (`log(Adj Close(t+63) / Adj Close(t))`). Ayrıca 21 seanslık ufuk da denendi.
- **Veri kaynakları:**
  - **Fiyat:** `2009–2025` günlük `close`, `adj_close`, `raw_price`, `stock_splits` (`1.243.692` satır). *(Henüz `Open, High, Low, Volume` yok.)*
  - **Temel (SEC EDGAR):** Son 8 çeyrek, 12 oran (`ep`, `bp`, `sp`, `fcfp`, `fcf_margin`, `fcf_growth_yoy`, `rev_growth_yoy`, `roa`, `gross_profitability`, `net_debt_to_assets`, `accruals_gap`, `current_ratio`) + LOO sektör z-skorları + eksik maskeleri + rapor yaşı.
  - **Makro (FRED/ALFRED + Stooq/GLD):** 9 günlük seri (`gold_ret_21d`, `gold_vol_63d`, `real_policy_rate_z`, `y2_chg_63d`, `term_spread`, `term_spread_chg_63d`, `cpi_yoy`, `vix_z`, `usd_broad_ret_63d`).
  - **SEC 8-K olayları (önbellekte 291/291 CIK):** `filingDate < t` kuralıyla olay sayısı, ani patlama oranı (`21d/126d`), son olay yaşı, Item kodları (`2.02`, `1.01`, `2.01`, `5.02`, `4.02`, `8.01`, `7.01`, `2.05`). *Not: `filings.recent` sınırı nedeniyle kapsam Fold 1 `%50.3`, Fold 2 `%75.4`, Fold 3 `%91.0`.*
- **PIT & İzolasyon Kuralları:**
  - Tüm teknik göstergeler ve günlük 60 seanslık fiyat dizileri **`t - 1` kapanışına kadar**.
  - Makro seriler ALFRED yayın geçmişiyle (tahmin gününde bilinen sürüm).
  - Geliştirme: 3 genişleyen walk-forward fold (`2017–18`, `2019–20`, `2021–22`, toplam 69 tarih, `20.079` satır).
  - `purge + embargo = horizon + 5` iş günü (63g ufukta fiilen 84–87 iş günü).
  - Otomatik plasebo sızıntı testi (tarih içi etiket karıştırma) ve 6/6 birim/nedensellik testi geçti.

## 2. Denediğimiz Teknikler ve Önemli Bulgular

### A. İlk Çekirdek Aşama (Arşiv)
- Özgün **SA-FiLM** (8 çeyreklik temel veri + yaş kapısı + FiLM makro modülasyon) T1–T5 yanlışlama testlerinde başarısız oldu (`NO-GO`).
- Eski çekirdek 2023–2025 finalinde (temel+makro, teknik yok) portföy net getirileri: `RF −%0.71`, `Lasso %0`, `XGB −%6.64`.

### B. Yeni 3 Sütunlu `src/lab/` Deneyleri (`2017–2022 Dev`, 69 tarih, `20 bps` L/S)
- **8 kollu ablation (`F`, `T`, `M`, `F+T`, `F+M`, `T+M`, `F+T+M`, `F+T+M+IX`):**
  - `M` (makro tek başına) = **`0.00000` Rank IC** (her 4 model/ufuk deneyinde de).
  - **`T+M`** 4 deneyin 4'ünde de 1. oldu: `XGB 21g: +0.0439`, `XGB 63g: +0.0343`, `LGB 63g (SMA20/50/200 dahil): +0.0411 (Sharpe +0.63)`, `RF 63g: +0.0216`.
  - **`F+T+M+IX`** 63g tüm modellerde 2. oldu (`XGB +0.0310`, `LGB +0.0301`).
- **Sert Feature Selection (`top-16/24`):** Ağaçlarda Rank IC'yi düşürdü, ancak **sıralı modellerde (`RNN/GRU/LSTM`) aşırı öğrenmeyi belirgin azalttı** (`GRU: −0.0116 → +0.0091`).
- **Seyrek kesit (`seq_len=6`, 21g aralıklı) vs Gerçek Günlük 60 Seans (`t-60..t-1`, 3 kanal: günlük log getiri, son güne göre yol, 10g volatilite):**
  - `LSTM`: `+0.0082` (6 kesit) → `+0.0253` (60g fiyat) → **`+0.0413`** (60g + Makro, `+%53.32` L/S).
  - `GRU`: `−0.0052` → `+0.0106` → `+0.0157` (60g+F+M) → **`+0.0236`** (`alpha_v3`, `date_rank`).
  - `RNN`: `+0.0028` → `−0.0347` (vanishing gradient; **`RNN << GRU << LSTM`**).
- **`SEC 8-K` (`news_company`):** 4 çiftin 4'ünde `ICIR` arttı ve `Fold 1` (`2017–18`) iyileşti (`Blend 70/30 + 8-K: +%57.09 L/S`), ancak kapsamın yüksek olduğu `Fold 2–3`'te Rank IC düştü (`ev_8k_covered` aktivite vekili riski).
- **`alpha_v3` Risk/Sektör Faktörleri + Dayanıklı Hedefler (`vol_scaled`, `date_rank`, `sector_centered`):**
  - Faktörler: `beta 63/126g`, `idio ret/vol`, `downside vol`, `skewness`, `52w low dist`, sektör-içi göreli momentum/RSI/vol.
  - **`LGB T+M+Alpha (vol_scaled)`**: **`+0.0484` Rank IC**, `ICIR 0.247`, **`3/3` pozitif fold** (`+0.0041`, `+0.0884`, `+0.0533`).
  - **`HYBRID 1 (LGB rank + XGB rank + LSTM 60g+M rank)`**: `+0.0459` Rank IC, **`+%66.63` L/S Net**, `Sharpe +0.49`, `Max DD −%8.54`.
  - **Tahmin korelasyonları:** `LGB ↔ XGB = 0.894`, `LGB ↔ LSTM = 0.209`, `XGB ↔ LSTM = 0.164`, `LGB ↔ GRU = 0.145`, `LSTM ↔ GRU = 0.147`.

### C. `2023–2025` Doğrulama Sonuçları (`33` tarih, `9.603` satır, `87` iş günü boşluk, `20 bps` L/S)
*(Şeffaflık: `2023–2025` dönemine daha önce pilot Ridge smoke testi, `holdout_eval_v1` ve `verify_alpha_v3` ile bakıldı; çoklu deneme/maruziyet yanlılığı dikkate alınmalı.)*

| Model | Rank IC | %95 CI (blok) | ICIR | Poz. Yıl | L/S Net | Sharpe | Max DD | `2023` | `2024` | `2025` |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `LSTM 60g+M (date_rank)` | `+0.0609` | `[-0.0106, +0.1374]` | `0.350` | `2/3` | `+%11.82` | `+0.47` | `-%7.22` | `-0.0171` | `+0.0537` | `+0.1744` |
| `HYBRID 1: LGB(r)+XGB(r)+LSTM(r)` | `+0.0402` | `[-0.0249, +0.1125]` | `0.227` | `2/3` | `+%4.43` | `+0.20` | `-%7.88` | `-0.0419` | `+0.0479` | `+0.1394` |
| `XGB T+M+Alpha (date_rank)` | `+0.0368` | `[-0.0181, +0.0956]` | `0.233` | `2/3` | `+%2.77` | `+0.14` | `-%5.31` | `-0.0201` | `+0.0470` | `+0.0992` |
| `LGB ALL+Alpha (date_rank)` | `+0.0358` | `[-0.0200, +0.0944]` | `0.244` | `3/3` | `-%1.51` | `-0.07` | `-%8.29` | `+0.0084` | `+0.0343` | `+0.0742` |
| `GRU 60g+F+M (date_rank)` | `+0.0287` | `[-0.0102, +0.0670]` | `0.278` | `3/3` | `+%3.07` | `+0.19` | `-%4.58` | `+0.0334` | `+0.0290` | `+0.0220` |
| `LGB T+M+Alpha (vol_scaled)` | `+0.0257` | `[-0.0361, +0.0938]` | `0.147` | `2/3` | `+%1.96` | `+0.09` | `-%10.07` | `-0.0580` | `+0.0241` | `+0.1395` |
| `Baseline: Valuation` | `-0.0122` | `[-0.0615, +0.0312]` | `-0.108` | `1/3` | `-%1.18` | `-0.10` | `-%3.47` | `-0.0307` | `+0.0100` | `-0.0171` |
| `Baseline: Momentum (63g)` | `-0.0299` | `[-0.0722, +0.0109]` | `-0.196` | `0/3` | `-%8.98` | `-0.35` | `-%16.19` | `-0.0424` | `-0.0290` | `-0.0147` |

*(Önceki `v2` holdout'ta ayrıca `50% T+M(MSE) + 50% T+M(Rank)` `+0.0483` Rank IC, `+%12.85` L/S Net, `+0.49` Sharpe verdi.)*

## 3. Senden İstediğimiz (Somut ve Eleştirel)
1. **Şu anki en güçlü hipotezler ve en büyük riskler/yanlılıklar neler?** (Özellikle `2023–2025` maruziyeti, 291 şirket sağkalım yanlılığı, `date_rank` hedefinin gerçek L/S kârlılığıyla ilişkisi, `LSTM`'nin 2025 ağırlıklı başarısı ve `GRU`'nun 3/3 istikrarı açısından değerlendir.)
2. **Nasıl daha ileri gideriz?** Aşağıdaki yönleri etki/risk/uygulama kolaylığına göre önceliklendir ve bilmediğimiz güçlü alternatifler öner:
   - Gerçek `OHLCV` (`Open, High, Low, Volume`) ekleyip 60–120 günlük `LSTM/GRU/1D-CNN/PatchTST` dizilerini zenginleştirmek
   - **Genel piyasa riski** (`FRED USEPUINDXD` veya makro haber skoru) + **şirket bazlı haber** (`SEC 8-K` tam arşiv / canlı `FinBERT`) iki-sistemli mimarisi
   - Temel veriden (`F`) daha güçlü sinyal çıkarmak (`QoQ/YoY` büyüme/kârlılık ivmesi, kazanç sürprizi, banka/finansal ayrımı)
   - `HuberLoss` yerine doğrudan **cross-sectional differentiable ranking loss** (ListNet, Pearson/Spearman surrogate, LambdaLoss) ve `LSTM/GRU` için doğru erken durdurma/regularization
   - Portföy katmanı: ham eşit ağırlıklı decile L/S yerine **risk/volatilite ölçekli, sektör-nötr, turnover-kontrollü** optimizasyon
3. **Elimizdeki bulgularla kendini kandırmamak (overfitting'i önlemek) için en fazla 3 somut, test edilebilir sonraki deney tasarla.** Her deney için: hipotez, eklenecek değişiklik, referans model, birincil metrik, başarı eşiği ve başarısız olursa ne yapacağımızı net yaz.
```
