"""
DiaData — FET445 Veri Madenciliği
Ekibin ORTAK veri hazırlama ve değerlendirme protokolü.

Tüm ekip üyeleri bu modülü kullanır; böylece
  * aynı temizleme, kodlama ve öznitelik türetme adımları,
  * aynı eğitim/test bölmesi (data/split.csv),
  * aynı çapraz doğrulama katları ve
  * aynı ölçütler
kullanılır ve üyelerin modelleme yolları adil biçimde karşılaştırılabilir.
"""
import os
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ----------------------------------------------------------------------------
# Sabitler
# ----------------------------------------------------------------------------
RANDOM_STATE = 42
DATA_DIR = "data"
DATA_PATH = os.path.join(DATA_DIR, "diabetic_data.csv")
SPLIT_PATH = os.path.join(DATA_DIR, "split.csv")

# Ölüm veya hospis ile sonuçlanan yatışlar (IDS_mapping.csv): bu hastalar tekrar yatamaz
EXPIRED_OR_HOSPICE = [11, 13, 14, 19, 20, 21]

# Kimlik sütunları: modele girmez
ID_COLS = ["encounter_id", "patient_nbr"]

# Sayı görünümlü ama aslında kategori kodu olan sütunlar
ID_CAT_COLS = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]

MED_COLS = ["metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
            "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
            "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide", "examide",
            "citoglipton", "insulin", "glyburide-metformin", "glipizide-metformin",
            "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone"]

BASE_NUM = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
            "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses", "age"]
FE_NUM = ["service_use", "n_meds_used", "n_med_changes", "meds_per_day", "diabetes_any_diag"]

# Eksik oranı bu eşiğin üzerindeki sütunlar (yalnızca EĞİTİM kümesinde ölçülür) çıkarılır
MISSING_DROP_THRESHOLD = 0.30

# Ortak ölçütler — BİRİNCİL ölçüt: ROC-AUC
PRIMARY = "roc_auc"
SCORING = {
    "roc_auc": "roc_auc",                       # birincil: eşikten bağımsız ayrım gücü
    "pr_auc": "average_precision",              # azınlık sınıfına odaklı, dengesizliğe duyarlı
    "f1": "f1",                                 # azınlık (<30) sınıfının F1'i, eşik = 0,5
    "balanced_accuracy": "balanced_accuracy",   # iki sınıfın duyarlılık ortalaması
}
METRIC_NAMES = {"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "f1": "F1 (<30)",
                "balanced_accuracy": "Dengeli doğruluk"}


# ----------------------------------------------------------------------------
# 1) Ham veriyi okuma
# ----------------------------------------------------------------------------
def load_raw(path=DATA_PATH):
    """Ham veriyi okur. Yalnızca '?' eksik değer kabul edilir.

    max_glu_serum ve A1Cresult sütunlarındaki 'None' değeri "test yapılmadı"
    anlamına gelir; eksik değer değildir. Bu yüzden pandas'ın 'None' metnini
    otomatik olarak NaN yapması kapatılır.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} bulunamadı. Veri setini UCI'den indirip data/ klasörüne koyun: "
            "https://archive.ics.uci.edu/dataset/296")
    raw = pd.read_csv(path, na_values=["?"], keep_default_na=False, low_memory=False)
    for c in ["max_glu_serum", "A1Cresult"]:
        raw[c] = raw[c].replace("", "None").fillna("None")
    return raw


# ----------------------------------------------------------------------------
# 2) Veriye bağlı olmayan (kurala dayalı) temizleme ve öznitelik türetme
#    Bu adımlar satır bazlıdır ve hiçbir istatistik öğrenmez → veri sızıntısı yok.
# ----------------------------------------------------------------------------
def icd9_group(code):
    """ICD-9 tanı kodunu Strack vd. (2014) gruplamasıyla 9 ana gruba indirger."""
    if pd.isna(code):
        return "Missing"
    code = str(code)
    if code.startswith(("V", "E")):
        return "Other"
    v = float(code)
    if 390 <= v <= 459 or int(v) == 785: return "Circulatory"
    if 460 <= v <= 519 or int(v) == 786: return "Respiratory"
    if 520 <= v <= 579 or int(v) == 787: return "Digestive"
    if int(v) == 250:                      return "Diabetes"
    if 800 <= v <= 999:                    return "Injury"
    if 710 <= v <= 739:                    return "Musculoskeletal"
    if 580 <= v <= 629 or int(v) == 788: return "Genitourinary"
    if 140 <= v <= 239:                    return "Neoplasms"
    return "Other"


def clean_and_engineer(raw):
    """Kurala dayalı temizleme + ortak öznitelik türetme. Hedef: target (1 = <30 gün)."""
    df = raw[~raw["discharge_disposition_id"].isin(EXPIRED_OR_HOSPICE)].copy()
    df["target"] = (df["readmitted"] == "<30").astype(int)
    df = df.drop(columns=["readmitted"])   # hedefin kaynağı; öznitelik olarak kullanılamaz

    for c in ["diag_1", "diag_2", "diag_3"]:
        df[c] = df[c].apply(icd9_group)
    df["age"] = df["age"].str.extract(r"\[(\d+)-")[0].astype(int) // 10
    df[ID_CAT_COLS] = df[ID_CAT_COLS].astype(str)

    # Ortak türetilmiş öznitelikler
    df["service_use"] = df["number_outpatient"] + df["number_emergency"] + df["number_inpatient"]
    df["n_meds_used"] = (df[MED_COLS] != "No").sum(axis=1)
    df["n_med_changes"] = df[MED_COLS].isin(["Up", "Down"]).sum(axis=1)
    df["meds_per_day"] = df["num_medications"] / df["time_in_hospital"]
    df["diabetes_any_diag"] = (df[["diag_1", "diag_2", "diag_3"]] == "Diabetes").any(axis=1).astype(int)
    return df.reset_index(drop=True)


# ----------------------------------------------------------------------------
# 3) Ortak eğitim/test bölmesi (indeksler data/split.csv'de saklanır)
# ----------------------------------------------------------------------------
def make_split(df, path=SPLIT_PATH, overwrite=False):
    """Hasta bazlı, katmanlı %80/%20 bölme. Sonuç encounter_id → split olarak kaydedilir.

    Dosya varsa yeniden üretilmez; tüm üyeler ve tüm ortamlar (yerel, Colab,
    farklı scikit-learn sürümleri) birebir aynı bölmeyi kullanır.
    """
    if os.path.exists(path) and not overwrite:
        return pd.read_csv(path)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    _, test_idx = next(sgkf.split(df, df["target"], df["patient_nbr"]))
    split = pd.DataFrame({"encounter_id": df["encounter_id"], "split": "train"})
    split.loc[test_idx, "split"] = "test"
    split.to_csv(path, index=False)
    return split


def columns_to_drop(train):
    """Hangi sütunların çıkarılacağına YALNIZCA eğitim kümesine bakarak karar verir."""
    miss = train.isna().mean()
    high_missing = sorted(miss[miss > MISSING_DROP_THRESHOLD].index)
    constant = sorted(c for c in train.columns
                      if c not in ID_COLS + ["target"] and train[c].nunique(dropna=False) <= 1)
    return high_missing, constant


def load_dataset(verbose=True):
    """Tüm üyelerin kullandığı ortak veri kümesini döndürür.

    Dönüş: dict(X_train, X_test, y_train, y_test, groups_train, num_cols, cat_cols, dropped)
    """
    df = clean_and_engineer(load_raw())
    split = pd.read_csv(SPLIT_PATH) if os.path.exists(SPLIT_PATH) else make_split(df)
    df = df.merge(split, on="encounter_id", how="left", validate="one_to_one")
    assert df["split"].notna().all(), "split.csv veri setiyle uyuşmuyor"

    train, test = df[df["split"] == "train"], df[df["split"] == "test"]
    high_missing, constant = columns_to_drop(train.drop(columns="split"))
    drop = high_missing + constant

    num_cols = BASE_NUM + FE_NUM
    cat_cols = [c for c in df.columns
                if c not in num_cols + ID_COLS + drop + ["target", "split"]]
    X_cols = num_cols + cat_cols

    data = dict(
        X_train=train[X_cols].reset_index(drop=True),
        X_test=test[X_cols].reset_index(drop=True),
        y_train=train["target"].to_numpy(),
        y_test=test["target"].to_numpy(),
        groups_train=train["patient_nbr"].to_numpy(),
        groups_test=test["patient_nbr"].to_numpy(),
        ids_test=test["encounter_id"].to_numpy(),
        num_cols=num_cols, cat_cols=cat_cols,
        dropped={"yüksek eksik (eğitimde > %30)": high_missing, "sabit": constant, "kimlik": ID_COLS},
    )
    if verbose:
        print(f"Eğitim: {len(train):,} yatış ({train['patient_nbr'].nunique():,} hasta) | "
              f"Test: {len(test):,} yatış ({test['patient_nbr'].nunique():,} hasta)")
        print(f"Pozitif oran — eğitim: {data['y_train'].mean():.4f}, test: {data['y_test'].mean():.4f}")
        print("Ortak hasta sayısı:", len(set(train["patient_nbr"]) & set(test["patient_nbr"])))
        print(f"Öznitelikler: {len(num_cols)} sayısal + {len(cat_cols)} kategorik")
        print("Çıkarılan sütunlar:", data["dropped"])
    return data


# ----------------------------------------------------------------------------
# 4) Ortak ön işleme
# ----------------------------------------------------------------------------
def make_preprocess(num_cols, cat_cols, scale=True):
    """İmputer, ölçekleyici ve One-Hot kodlayıcı — her katmanda yalnızca eğitim verisinden öğrenilir."""
    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("sc", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="Unknown")),
                          ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                min_frequency=20, sparse_output=False))]), cat_cols),
    ], verbose_feature_names_out=False)


# ----------------------------------------------------------------------------
# 5) Ortak değerlendirme protokolü
# ----------------------------------------------------------------------------
def cv_splitter(n_splits=5):
    """Eğitim kümesi içinde hasta bazlı, katmanlı k-katlı ÇD (tüm üyeler için aynı katlar)."""
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)


def cross_validate_model(pipe, X, y, groups, n_splits=5):
    """5 katlı ÇD: her ölçüt için ortalama ve ss, eğitim skorları ve süre."""
    r = cross_validate(pipe, X, y, groups=groups, cv=cv_splitter(n_splits), scoring=SCORING,
                       return_train_score=True, n_jobs=1)
    out = {}
    for k in SCORING:
        out[f"cv_{k}_mean"] = r[f"test_{k}"].mean()
        out[f"cv_{k}_sd"] = r[f"test_{k}"].std()
        out[f"train_{k}_mean"] = r[f"train_{k}"].mean()
    out["fit_time_s"] = r["fit_time"].mean()
    return out


def test_scores(fitted, X_test, y_test, threshold=0.5):
    """Test kümesi skorları — yalnızca en sonda, bir kez çağrılır."""
    p = fitted.predict_proba(X_test)[:, 1]
    pred = (p >= threshold).astype(int)
    return {"test_roc_auc": roc_auc_score(y_test, p),
            "test_pr_auc": average_precision_score(y_test, p),
            "test_f1": f1_score(y_test, pred),
            "test_balanced_accuracy": balanced_accuracy_score(y_test, pred)}, p


def n_features_out(fitted):
    """Tam eğitim kümesinde eğitilmiş Pipeline'ın modele verdiği öznitelik sayısı."""
    steps = dict(fitted.named_steps)
    if "select" in steps:
        return int(steps["select"].get_support().sum())
    return len(steps["prep"].get_feature_names_out())


def selected_feature_names(fitted):
    names = fitted.named_steps["prep"].get_feature_names_out()
    if "select" in fitted.named_steps:
        names = names[fitted.named_steps["select"].get_support()]
    return list(names)


def comparison_table(rows):
    """Her not defterinin sonundaki karşılaştırma tablosu (okunabilir biçim)."""
    df = pd.DataFrame(rows)
    show = pd.DataFrame({"Model": df["model"], "Öznitelik alt kümesi": df["subset"],
                         "Öznitelik sayısı": df["n_features"]})
    for k, name in METRIC_NAMES.items():
        show[f"ÇD {name}"] = [f"{m:.3f} ± {s:.3f}" for m, s in zip(df[f"cv_{k}_mean"], df[f"cv_{k}_sd"])]
    show["Eğitim ROC-AUC"] = df["train_roc_auc_mean"].round(3)
    show["Aşırı öğrenme farkı (eğitim − ÇD)"] = (df["train_roc_auc_mean"] - df["cv_roc_auc_mean"]).round(3)
    for k, name in METRIC_NAMES.items():
        show[f"Test {name}"] = df[f"test_{k}"].round(3)
    show["Eğitim süresi (sn/kat)"] = df["fit_time_s"].round(1)
    return show


def highlight_best(show, raw_rows):
    """Her ölçütte en iyi değeri kalın gösteren Styler (ÇD ortalamasına göre)."""
    raw = pd.DataFrame(raw_rows)
    bold = pd.DataFrame("", index=show.index, columns=show.columns)
    for k, name in METRIC_NAMES.items():
        bold.loc[raw[f"cv_{k}_mean"].idxmax(), f"ÇD {name}"] = "font-weight: bold; background-color: #e8f0fe"
        bold.loc[raw[f"test_{k}"].idxmax(), f"Test {name}"] = "font-weight: bold; background-color: #e8f0fe"
    return show.style.apply(lambda _: bold, axis=None)


class Timer:
    def __enter__(self):
        self.t = time.time(); return self

    def __exit__(self, *a):
        self.s = time.time() - self.t
