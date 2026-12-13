# Deney kodu: allhypo verisinde sızıntı kontrollü dengeleme deneyi

Makaledeki her tablo ve şekil bu klasördeki betiklerle üretilir.

## Çalıştırma

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
./run_all.sh            # sonuçlar results/ altına yazılır (~5 dk, 10 çekirdek)
```

## Betikler

| Betik | Görev |
|---|---|
| `s0_download.py` | Veriyi UCI'den indirir, SHA-256 özetlerini doğrular |
| `s1_train_select.py` | 5 tohum × 108 yapılandırmayı eğitir, doğrulamada puanlar, seçimleri dondurur (test kümesiyle puanlama yapmaz) |
| `s2_validation_analysis.py` | S1–S3 doğrulama analizleri |
| `s3_test_eval.py` | Dondurulmuş seçimleri testte bir kez değerlendirir; yeniden eğitilen model doğrulama eşiğini aynen üretmezse durur |
| `s4_synthetic_audit.py` | S5: kopya oranı, Gower DCR, yedi kural, KS |
| `s5_test_peeking_demo.py` | S6 gösterimi (nihai seçimi etkilemez) |
| `s6_figures_summary.py` | Şekil 4.1–4.6, `environment.json`, `summary.md` |
| `pilot_ctgan_conditional.py` | Bölüm 3.4'teki CTGAN pilotu (yalnızca doğrulama) |
| `check_reproducibility.py` | İki tam çalıştırmanın tablolarını karşılaştırır |

Ortak tanımlar (veri temizliği, bölme, ön işleme, dengeleme, modeller, seçim kuralı) `common.py` içindedir.

## Tekrar üretilebilirlik

```bash
./run_all.sh results_run2
.venv/bin/python check_reproducibility.py results results_run2
```

Son karşılaştırma: 18/18 tablo aynı, en büyük fark 4,4 × 10⁻¹⁶ (`results/reproducibility_check.txt`).
