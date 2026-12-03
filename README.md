# DiaData — Diyabet Hastalarında 30 Günlük Tekrar Yatış Tahmini

**İstanbul Topkapı Üniversitesi · FET445 Veri Madenciliği · Dönem Projesi**

> Hangi diyabet hastaları taburcu olduktan sonraki 30 gün içinde tekrar hastaneye yatırılır?

## Ekip

| Üye | Öğrenci No | Sorumluluk |
|---|---|---|
| Timur Batyrkul | 22040101173 | Veri temizleme, ön işleme, temel model, Lojistik Regresyon, XGBoost, değerlendirme |
| Muhammet Ali Cure | 23040101006 | Keşifsel veri analizi (EDA), özellik mühendisliği, Karar Ağacı, Random Forest, K-Means risk analizi |

## Veri seti

[Diabetes 130-US Hospitals for Years 1999–2008](https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008) — UCI Machine Learning Repository, CC BY 4.0.
101.766 yatış kaydı, 50 sütun. Hedef: `readmitted` → `<30` = 1, `>30` ve `NO` = 0 (pozitif sınıf %11,2).

Veri dosyası depoya eklenmemiştir. `diabetic_data.csv` dosyasını notebook ile aynı klasöre koyun; dosya yoksa notebook veriyi `ucimlrepo` ile otomatik indirir.

## Yöntem özeti

1. **Temizleme:** ölüm/hospis ile sonuçlanan yatışlar çıkarıldı; yüksek eksikli (`weight`, `payer_code`, `medical_specialty`) ve sabit değerli sütunlar elendi.
2. **Dönüşüm:** ICD-9 tanı kodları 9 hastalık grubuna indirgendi; `age` sıralı kodlandı; kimlik kodu görünümlü sütunlar kategorik işlendi.
3. **Özellik mühendisliği:** `service_use`, `n_meds_used`, `n_med_changes`, `meds_per_day`, `diabetes_any_diag`.
4. **Hasta bazlı bölme:** `StratifiedGroupKFold` ile %80 eğitim / %20 test; aynı hasta iki kümede birden yer almaz.
5. **Modeller:** Dummy, Lojistik Regresyon (class_weight ve SMOTE), Karar Ağacı, Random Forest, XGBoost.
6. **Değerlendirme:** 5 katlı hasta bazlı çapraz doğrulama, RandomizedSearchCV, eğitim kümesinde F1'e göre eşik seçimi, test kümesinde tek seferlik değerlendirme (ROC-AUC, PR-AUC, F1, Recall, Precision).
7. **K-Means:** klinik kullanım özniteliklerine göre hasta risk profilleri.

## Çalıştırma

```bash
pip install -r requirements.txt
jupyter notebook DiaData_FET445.ipynb
```

Google Colab'da: notebook'u açın, `diabetic_data.csv` dosyasını yükleyin, `!pip install imbalanced-learn` çalıştırın ve "Tümünü çalıştır" deyin.

## Depo yapısı

```
├── DiaData_FET445.ipynb      # tüm analiz
├── requirements.txt
├── outputs/
│   ├── figures/              # rapordaki tüm grafikler
│   ├── cv_results.csv        # çapraz doğrulama sonuçları
│   ├── tuning_results.csv    # en iyi hiperparametreler
│   ├── test_results.csv      # test kümesi metrikleri
│   ├── test_auc_ci.csv       # ROC-AUC %95 güven aralıkları
│   └── kmeans_profiles.csv   # küme profilleri
└── README.md
```

## Kaynaklar

1. J. Clore, K. Cios, J. DeShazo, B. Strack, "Diabetes 130-US Hospitals for Years 1999–2008," UCI Machine Learning Repository, 2014. doi:10.24432/C5230J
2. B. Strack vd., "Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records," *BioMed Research International*, 2014, 781670.
