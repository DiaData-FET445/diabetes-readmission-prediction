# DiaData — Diyabet Hastalarında 30 Günlük Tekrar Yatış Tahmini

**İstanbul Topkapı Üniversitesi · FET445 Veri Madenciliği · Final Projesi · Rota: Sınıflandırma**

> **Araştırma sorusu:** Hangi diyabet hastaları taburcu olduktan sonraki 30 gün içinde tekrar hastaneye yatırılır?

| Üye | Öğrenci No | Öznitelik seçim yolu | Modeller |
|---|---|---|---|
| Timur Batyrkul | 22040101173 | Gömülü: L1 / Lasso | Dummy · Lojistik Regresyon · Naive Bayes · XGBoost · AdaBoost |
| Muhammet Ali Cure | 23040101006 | Filtre: ANOVA F | Dummy · Karar Ağacı · k-NN · Random Forest · Extra Trees |

- **Rapor:** `TimurBatyrkul_22040101173_DiaData_FET445_ProjectReport.pdf` *(eklenecek)*
- **Sunum:** `TimurBatyrkul_22040101173_DiaData_FET445_Presentation.pptx`
- **Sunum videosu:** `TimurBatyrkul_22040101173_DiaData_FET445_Presentation.mp4` (9 dk 37 sn) · YouTube: https://youtu.be/uJAqQJkfiao

## Veri seti

J. Clore, K. Cios, J. DeShazo, B. Strack, "Diabetes 130-US Hospitals for Years 1999–2008," UCI Machine Learning Repository, 2014, doi: [10.24432/C5230J](https://doi.org/10.24432/C5230J). Lisans: CC BY 4.0.

Veri dosyası depoda `data/diabetic_data.csv` olarak bulunur. Elle indirmek için: [UCI sayfası](https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008) → zip içindeki `diabetic_data.csv` dosyasını `data/` klasörüne koyun.

## Ortak protokol (tüm üyeler için aynı)

Tüm ortak adımlar `ortak.py` modülündedir:

- **Temizleme:** ölüm/hospis yatışları çıkarılır; hedef `<30` → 1. Eğitimde %30'dan fazla eksik olan veya sabit kalan sütunlar çıkarılır.
- **Öznitelik türetme:** ICD-9 → 9 tanı grubu, `service_use`, `n_meds_used`, `n_med_changes`, `meds_per_day`, `diabetes_any_diag`.
- **Bölme:** hasta bazlı, katmanlı %80/%20. Bölme `data/split.csv` dosyasında (`encounter_id → train/test`) saklanır; herkes ve her ortam aynı bölmeyi kullanır.
- **ÇD:** eğitim kümesinde hasta bazlı 5 katlı `StratifiedGroupKFold`, `random_state = 42`.
- **Ölçütler:** **ROC-AUC (birincil)**, PR-AUC, F1 (<30 sınıfı), dengeli doğruluk.
- **Sızıntı önleme:** eksik doldurma, ölçekleme, kodlama, öznitelik seçimi ve yeniden örnekleme her ÇD katında Pipeline içinde öğrenilir. Hiperparametreler yalnızca eğitimde ayarlanır; test kümesi en sonda bir kez kullanılır.

## Çalıştırma sırası

```bash
pip install -r requirements.txt
jupyter notebook
```

| Sıra | Notebook | Yazan | İçerik | Süre* |
|---|---|---|---|---|
| 1 | `MuhammetAliCure_23040101006_DiaData_FET445_1.ipynb` | Muhammet Ali Cure | Veri tanıtımı, veri sözlüğü, ortak bölme, EDA (yalnızca eğitim) | ~1 dk |
| 2 | `TimurBatyrkul_22040101173_DiaData_FET445_1.ipynb` | Timur Batyrkul | L1 seçimi, 5 model × 2 alt küme, karşılaştırma tablosu | ~20 dk |
| 3 | `MuhammetAliCure_23040101006_DiaData_FET445_2.ipynb` | Muhammet Ali Cure | ANOVA F seçimi, 5 model × 2 alt küme, karşılaştırma tablosu | ~15 dk |
| 4 | `TimurBatyrkul_22040101173_DiaData_FET445_2.ipynb` | Timur Batyrkul | Ekip tablosu, adalet analizi, hata analizi | <1 dk |

\*2 çekirdekli bir dizüstü bilgisayarda yaklaşık süre. 2. ve 3. notebook'lar birbirinden bağımsızdır; 4. notebook ikisinin `results/` çıktılarını kullanır.

**Google Colab:** her notebook'un ilk kod hücresi depoyu otomatik klonlar ve eksik paketleri kurar; "Tümünü çalıştır" yeterlidir.

## Depo yapısı

```
├── ortak.py                     # ortak veri hazırlığı ve değerlendirme protokolü
├── data/
│   ├── diabetic_data.csv        # ham veri (UCI, CC BY 4.0)
│   └── split.csv                # ortak eğitim/test bölmesi (encounter_id → train/test)
├── *_FET445_1.ipynb, *_FET445_2.ipynb   # üyelerin numaralı notebook'ları
├── results/                     # tablolar: veri sözlüğü, karşılaştırma tabloları, ekip tablosu, adalet ve hata analizi
├── figures/                     # rapordaki tüm grafikler
├── requirements.txt
└── README.md
```

## Yeniden üretilebilirlik

Sabit tohum değeri (`RANDOM_STATE = 42`), depoda saklanan bölme dosyası ve göreli veri yolları kullanılır. Notebook'lar baştan sona hatasız çalışır.

Kod geliştirmede yapay zeka asistanından (Claude) yararlanılmıştır.
