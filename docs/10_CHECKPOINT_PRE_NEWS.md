# Checkpoint — `checkpoint-pre-news` (Haber Fazı Öncesi Güvenli Geri Dönüş Noktası)

**Tarih:** 20 Aralık 2026  
**Git Tag:** `checkpoint-pre-news`  
**Önceki kilitli commit:** `fcad032`

Bu noktaya istediğin zaman dönmek için:
```bash
git checkout checkpoint-pre-news
```
*(Yeni bir deneme dalına geçmek için: `git checkout -b exp/news-and-alpha`)*

---

## Bu Noktada Elimizde Sabit Duran Sonuçlar

### 1. Tam Beta / Vol / Sektör-Nötr Rank IC (`2012–2026`)
- **`12-1 Momentum`** (lider): `2012–16: +0.0205` · `2017–22: +0.0181` · `2023–25: +0.0366` · `2026: +0.0516`
- **`Arm 2: Mom+Rev+LowVol`**: `2012–16: +0.0185` · `2017–22: +0.0170` · `2023–25: +0.0185` · `2026: +0.0408`
- **`GRU 60g+F+M (date_rank, 5s)`**: `2017–22: +0.0154` · `2023–25: +0.0214`
- **`LGB T+Alpha+EAR (Arm 1, 10s)`**: `2017–22: +0.0114` · `2023–25: +0.0113` · `2026: +0.0079`
- `LGB T+M (vol_scaled, 10s)`: `2017–22: +0.0154` · `2023–25: −0.0005`
- `XGB T+M (date_rank, 10s)`: `2017–22: +0.0036` · `2023–25: +0.0081`
- `LSTM 60g+M (date_rank, 5s)`: `2017–22: +0.0022` · `2023–25: −0.0046`

### 2. Yüksek Güçlü `PEAD / EAR` Olay Çalışması (`20.831` `Item 2.02` olayı, `2009–2025`)
- `+2 → +21d`: `+0.162%` (`t = +0.90`)
- `+2 → +42d`: `+0.147%` (`t = +0.50`)
- `+2 → +60d`: `−0.144%` (`t = −0.38`)

### 3. `beat_leader_v1` ve `Cand 1` Ham / `20 bps` Net L/S
- `102d` Nötr IC: `12-1 Mom +0.0241` vs `Idio Mom +0.0299` (`Δ=+0.0058`, `%90 GA [−0.0038, +0.0159]`) vs `50% Mom + 50% GRU +0.0273` (`Δ=+0.0032`, `%90 GA [−0.0139, +0.0198]`).
- `20 bps` Net L/S'te `12-1 Mom`, `4` dönemin `3`'ünde (`2012–16`, `2017–22`, `2026`) `Idio Mom`'u geçti (`2026 ek rapor`: `+%5.40` vs `+%2.50`).

### 4. Korunan Veri ve Manifestler
- `configs/deney2_2026_v3.json` (`ce3ce5547869b3e8c65e42d9ce805789253308d1530fd6df4a35dce6637cc3ea`)
- `configs/forward_2027_v1.json` (`bd54c5c0748d7d4bb748401d3c78b99c2b045192c24e77c3a01c7984ad5123a5`)
- `data/interim/ohlcv_full.parquet` (`291` CIK, `1.243.692` satır, `2009–2025`)
- `data/interim/sec_8k_full_archive.parquet` (`111.148` `8-K`, `28.438` `Item 2.02`, `1994–2026`)
- `artifacts/lab/trials.jsonl` (`40` kayıt)

---

## Sıradaki Aşama (`exp/news-and-alpha`)
1. **Genel piyasa riski haberleri (`news_macro`):** FRED `USEPUINDXD` (günlük EPU) vb.
2. **Şirket bazlı haberler (`news_company`):** `SEC 8-K` tam arşiv olay sinyalleri (kapsam eşitlenmiş) + canlı/tarihsel haber & duygu tasarımı.
3. **`12-1 Momentum`'u geçmeye yönelik yeni düşük-serbestlikli ve bilgi-zengin teknikler.**
