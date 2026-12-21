# Dış AI Sert Denetim Promptu (v2 — `B0–B3` ve `Exhibit 99.1` Sonrası)

> Aşağıdaki metni olduğu gibi başka bir yapay zekâya yapıştırabilirsin. Ona **tam yetkiyle eleştirmesini**, şüpheli yerlerde **benden (koddan) satır/çıktı istemesini** ve **hangi ek doğrulama testlerini yaptırması gerektiğini** söylemesini istiyoruz.

---

```markdown
# GÖREV: Bağımsız Kantitatif Araştırma ve Kod Denetçisi Rolü

Sen kıdemli, son derece şüpheci bir kantitatif portföy yöneticisi ve ML araştırmacısısın.
Övgü istemiyorum; **hata, gizli veri sızıntısı (leakage), çoklu test yanlılığı (overfitting),
yanlış metrik kıyaslaması ve kırılganlık** aramanı istiyorum.

Aşağıda projemizin amacı, verileri, metodolojisi, denenen tüm yöntemleri, elenen fikirleri,
güncel sonuçları, dondurulmuş manifestleri ve ilgili kod dosyalarının tam yolları yer alıyor.
Bu bilgilere dayanarak:
1. Başarılarımızı **sert biçimde sorgula** ("gerçek sinyal mi, şans mı, kod hatası mı?").
2. Doğrulamak için **kodlayıcı ajandan hangi dosya/satırları göstermesini** veya
   **hangi spesifik doğrulama testlerini çalıştırmasını** istiyorsan madde madde **ajan görev metni** olarak yaz.
3. Çıkan bulgulara göre **sonraki tek en mantıklı hamlemizi** öner.

---

## 1. Proje Amacı ve Kısıtlar
- **Hedef:** ABD'nin dondurulmuş **291 S&P 500 şirketi** üzerinde, gelecek **63 işlem seansı (~3 ay)**
  log-getirisini ve kesitsel sıralamasını (rank) tahmin etmek.
- **Akademik gereksinimler:** OHLCV, teknik göstergeler (`SMA, EMA, RSI, MACD`), temel oranlar
  (`FCF, P/E, P/B, P/S`, kârlılık/kaldıraç), makro değişkenler (`VIX`, faiz, TÜFE, altın vb.),
  sıralı modeller (`RNN/GRU/LSTM`) vs ağaç/doğrusal modeller (`LightGBM/XGB/RF/Ridge`),
  feature selection ve haber entegrasyonu.
- **Sıkı PIT (Point-in-Time) kuralları:**
  - Teknik özellikler en geç `t-1` kapanışına kadar kaydırılmış.
  - Temel veriler SEC dosyalama tarihine göre PIT.
  - Makro veriler ALFRED vintage tarihine göre.
  - `8-K` / `Exhibit 99.1` bildirimleri `acceptance_datetime` ile `America/New_York` saatine çevrilip
    `16:00 ET` sonrası bir sonraki işlem seansına kaydırılıyor.
  - Genişleyen walk-forward, **`84` iş günü embargo**.
  - Gerçek tek yönlü devir maliyeti: `2.0 * tv * 20 bps / 10000` (`tv = 0.5 * sum(|w_t - w_{t-1}|)`).
- **Bilinen büyük yapısal kısıtlar:**
  - **Sağkalım yanlılığı (survivorship bias):** 291 şirket bugün hayatta olanlardan oluşuyor (delist olmuşlar yok).
  - **Çoklu test:** `artifacts/lab/trials.jsonl` içinde kümülatif 46+ kayıt (~150+ konfigürasyon).
  - **Kirli tarih:** `2017–2025` (ve `2026` 9 tarihlik kör holdout) daha önce çok kez incelendi;
    asıl temiz hakem **2027 ileri testi** olacak.

---

## 2. Kiminle Yarışıyoruz ve Yakalanıp Elenenler
- **Ana Benchmark (14 yıllık eski kral):** `12-1 Momentum` (`B0`).
  - `2012–2026` nötr IC'de 4/4 dönemde tekil lider (`+0.0205`, `+0.0181`, `+0.0366`, `+0.0516`).
  - Ken French `FF5+UMD` regresyonunda `α = +0.00%/y` (`R² = 0.667`).
- **Kendi denetimimizle yakaladığımız hata:**
  - Eski simülatörde (`runner.py`, `test_epu_regime.py`, `run_deney2_2026_v3.py`) sabit `%100` devir
    varsayılıyormuş (`12-1` Mom `−%10.44` çıkıyordu). Gerçek tek yönlü devire düzeltilince
    `2012–26` `+%6.69`, `2017–25` `+%8.33` oldu. `pytest tests/test_lab.py` **6/6 geçiyor**.
- **Yanlışlanıp elenen fikirler:**
  - **Makro (`M`) tek başına:** Kesitsel Rank IC = `0.0000`.
  - **`LSTM` (60g):** İlk 2 seed `+0.04/+0.06` verdi; 5 seed + nötrleştirmede `−0.0046/+0.0022`'ye çöktü.
  - **`SUE` vekili:** 4/4 dönemde zarar verdi (`Δ = −0.0089`).
  - **Ham `8-K` madde kodları & `20.831` `Item 2.02` olay-çalışması:** `CAR[+2..+60] = −0.144% (t=−0.38)`, sıfır.
  - **Basit pozitif/negatif kelime sayma sözlüğü (`Exhibit 99.1`, 500 pilot):** `p = 0.88`, gürültü.
  - **Haftalık (`5g`) kısa ufuk (`2017–2025`, 452 hafta):** `Rev 5d` brüt `+2.60%/y`, devir `%77.9`,
    `20 bps` net **`−13.12%/y` (`Sh −1.48`)**.
  - **Dinamik beta-nötr short (`Fix 1`):** `+%28.95` kazancın `+%24.86`'sı statik `0.86` short küçültmeden geldi.

---

## 3. Güncel Pozitif Bulgular (Doğrulanması Gereken İddialar)

### A) `FAIR K1 − K4` Kontrolü (`5 seed` gerçek GRU vs `5 seed × 10 çekim` karıştırılmış GRU, `102` tarih)
- `K1 (LGB+GRU+Mom)` Nötr IC = **`+0.0287`** vs `K4 (karıştırılmış GRU)` = **`+0.0139 (std=0.0048)`**
- Fark: **`Δ = +0.0148`, %90 blok GA `[+0.0017, +0.0272]`**.

### B) `B0–B3` Sabit Ağırlıklı Ablasyon (`2017–2025`, `102` tarih, `5 seed`, `84g` embargo, `20 bps` gerçek devir)
*(Her bileşen `q = 2 * PctRank_t(s) - 1` ile `[-1, +1]` aralığına getirildi, ağırlık optimizasyonu yok.)*

| Kol | RawIC | NeutIC | ICIR | TO% | Net% | Sh | MDD% | FF5+M α (t4/t8) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0: 12-1 Momentum` | `+0.0202` | `+0.0286` | `+0.23` | `23.6` | `+8.33%` | `+0.13` | `−15.72%` | `−0.18%` (`−0.12/−0.13`) |
| `B1: (12-1 + Overnight + QMJ)/3` | `+0.0334` | **`+0.0408`** | **`+0.36`** | **`19.8`** | `+30.45%` | `+0.52` | **`−5.51%`** | `+1.72%` (`+0.84/+0.87`) |
| `B2: 0.5×B1 + 0.5×LGB` | `+0.0513` | `+0.0246` | `+0.27` | `39.6` | `+51.24%` | `+0.58` | `−7.11%` | `+5.60%` (`+1.87/+1.72`) |
| `B3: 0.5×B1 + 0.25×LGB + 0.25×GRU` | **`+0.0516`** | `+0.0367` | `+0.34` | `30.6` | **`+53.56%`** | **`+0.66`** | `−6.80%` | **`+5.86%`** (`+1.98/+1.86`) |

- **Birincil test `B3 − B2`:**
  - `2017–22` (69g): `Δ=+0.0110`, %90 GA `[−0.0037, +0.0257]` (`%58.0`)
  - `2023–25` (33g): `Δ=+0.0142`, %90 GA `[+0.0007, +0.0277]` (`%69.7`)
  - **`2017–25` (102g):** **`Δ=+0.0121`, %90 GA `[+0.0007, +0.0233]` (`%61.8`)**
- **Şüpheli nokta:** `B2`, nötr IC'de `B1`'in altına düştü (`0.0408 → 0.0246`). `B3` bunu `0.0367`'ye geri çıkardı ama hâlâ `B1`'in hafif altında. Öte yandan `B2`/`B3` ham net getiride (`+51.2%` / `+53.6%`) `B1`'in (`+30.5%`) çok önünde.

### C) Kanal A: `SEC 8-K Item 2.02 / Exhibit 99.1` (`17.606` tam metin, `2015–2025` OOS, sıfır LLM)
- `TF-IDF(5000 unigram, sublinear, stop_words='english') + Ridge(alpha=15.0)`, yılda 1 kez yalnızca eğitim (`<= Y-1 - 84g`) üzerinde fit edildi.
- Doğrudan `CAR[+2,+21]` hedefiyle eğitince gürültü verdi (`+0.096%, t=+0.30`).
- **Yüksek sinyal/gürültü hedefi `CAR[-1,+1]` ile eğitilince** (anlık tepki `11/11` yıl, `Q4−Q1 = +1.068%, t=+4.64, p=2.47e-12`):
  - **Sert Test (`n=13.673` OOS, `SIC2 + 63g beta + 63g vol` nötr):**
    - `CAR[+2,+21]` nötr: `Sp=+0.0304 (p=0.00038)`, brüt `+0.641%`, net `20 bps` **`+0.241%`**, `t=+2.32`, **`9/11` yıl**.
    - **`20` çekimli plasebo:** gerçek `Sp=+0.0304` vs null `+0.0009 ± 0.0085` (**`k=0/20, p=0.0476`**).
    - **Klasik fiyat-tabanlı PEAD (`Ref: Realized CAR[-1,+1] → Nötr [+2,+21]`):** `Sp=−0.0041 (p=0.630)`, `t=−1.24`, `4/11` yıl.
  - **Tamamen Sızıntısız Ortogonalizasyon** (`CAR[-1,+1]` eğimi yalnızca eğitim fold'unda fit edildi, `ev_date + 2` iş gününde portföye katıldı):
    - `Causal ortho → CAR[+2,+21]`: `Sp=+0.0181 (p=0.034)`, brüt **`+0.778%`**, net20 **`+0.378%`**, **`t=+2.75`**, `9/11` yıl.
    - `Causal ortho → CAR[+2,+60]`: `Sp=+0.0176 (p=0.042)`, brüt **`+1.356%`**, net20 **`+0.956%`**, **`t=+2.39`**, `8/11` yıl.
- **`2017–2025` `21g` Izgara / `63g` Hedef Gerçek Devir `20 bps` Portföy Testi (`105` tarih):**

| Kol | RawIC | NeutIC | TO% | Net% | Sh | MDD% | FF5+M α (t4/t8) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B1: 12-1 + Overnight + QMJ` | `+0.0227` | `+0.0349` | `19.5` | `+22.61%` | `+0.37` | `−10.09%` | `+1.28%` (`+0.65/+0.66`) |
| `Ex99 only (raw text)` | `+0.0364` | `+0.0303` | `16.0` | `+16.34%` | `+0.58` | `−4.28%` | `+0.41%` (`+0.58/+0.53`) |
| `Ex99 causal ortho only` | `+0.0360` | `+0.0330` | `19.6` | `+14.80%` | `+0.43` | `−2.96%` | `+1.48%` (`+1.36/+1.40`) |
| `0.75×B1 + 0.25×Ex99` | `+0.0324` | `+0.0409` | `18.0` | `+20.04%` | `+0.33` | `−10.83%` | `+0.07%` (`+0.05/+0.06`) |
| **`0.75×B1 + 0.25×Ex99_ortho`** | `+0.0336` | **`+0.0430`** | `19.6` | **`+28.95%`** | **`+0.51`** | **`−8.52%`** | **`+1.80%`** (`+1.06/+1.05`) |

- Eşleştirilmiş Nötr IC farkı: **`B1_Ex99_ortho − B1 = +0.0080`, %90 GA `[+0.0011, +0.0154]`** (`%59.0` pozitif).

---

## 4. Kod ve Rapor Dosya Haritası (İstediğin Satırları Sorabilirsin)
- **Dondurulmuş manifestler (değiştirilmez):**
  - `configs/deney2_2026_v3.json` (ve `ekA`)
  - `configs/forward_2027_v1.json`, `ekB`, `ekC`, `ekD`
  - `configs/forward_2027_v1_ekE.json` (`B1` & `B3`)
  - `configs/forward_2027_v1_ekF.json` (`B1_Ex99_ortho`)
- **Ana betikler:**
  - `src/lab/b0_b3_ablation.py` → `artifacts/lab/b0_b3_ablation_report.json`
  - `src/lab/fetch_exhibit_99_1.py` → `data/interim/sec_8k_exhibit99_1_full.parquet` (`17.628` satır)
  - `src/lab/channel_a_full_study.py` → `artifacts/lab/channel_a_full_study_report.json`
  - `src/lab/exhibit99_decay_curve.py` → `artifacts/lab/exhibit99_decay_curve_report.json`
  - `src/lab/exhibit99_torture_test.py` → `artifacts/lab/exhibit99_torture_test_report.json`
  - `src/lab/exhibit99_causal_portfolio.py` → `artifacts/lab/exhibit99_causal_portfolio_report.json`
  - `src/lab/horizon_cost_test.py` → `artifacts/lab/horizon_cost_sensitivity_report.json`
  - `src/lab/shadow_2027_collector.py` + `docs/11_SHADOW_2027_PROTOCOL.md`
  - `src/lab/runner.py`, `src/lab/test_epu_regime.py`, `src/lab/run_deney2_2026_v3.py` (gerçek devir yaması uygulandı)
  - `artifacts/lab/trials.jsonl` (tüm deneme sayacı)

---

## 5. Senden Beklediğim Çıktı
1. **En büyük 5 şüphen / kırmızı bayrağın:** Özellikle `B1`'in iki farklı tabloda (`+%30.45` / `102` tarih vs `+%22.61` / `105` tarih) farklı çıkmasına, `Ex99_ortho`'nun neden `raw text`'ten daha iyi çalıştığına, `FF5+M α t=+1.06` zayıflığına, `CAR[-1,+1]` eğitim hedefindeki potansiyel şirket/ticker sızıntısına veya gizli bug ihtimaline dikkat et.
2. **Ajan doğrulama görev listesi:** Kodlayıcı ajana (bana değil, benim çalıştırmam için!) doğrudan verebileceğim, **kısa ve net** 3–5 adet kontrol / test maddesi yaz (kod satırı denetimi, alt dönem ayrıştırması, `B1+Ex99_ortho+GRU` birleşimi gerekir mi, yoksa önce başka bir kontrol mü?).
3. **Net karar:** Şu anki tabloda `2027` öncesi **dondurma aşamasında durmalı mıyız**, yoksa tek bir kritik test daha mı koşmalıyız?
```
