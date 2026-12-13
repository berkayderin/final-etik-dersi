"""Ortak tanımlar: veri yükleme, temizlik, bölme, ön işleme, dengeleme, modeller, ölçütler.

Tüm betikler (s0–s6) bu modülü kullanır. Rastgelelik yalnızca tohumdan türetilir.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
RESULTS = Path(os.environ.get("RESULTS_DIR", ROOT / "results"))
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
S1_DIR = RESULTS / "s1"

SEEDS = [13, 42, 101, 2025, 31337]
N_BOOT = 2000

UCI_URL = "https://archive.ics.uci.edu/static/public/102/thyroid+disease.zip"
SHA256 = {
    "allhypo.data": "273bfa43c6ad226204cb42d17365143723786db447b074abb71a23a632c1ff53",
    "allhypo.test": "4dc8a3964d76944ad84e7c242c7155684a3d603576245f2ed64e2c6d072d9422",
}

COLUMNS = (
    "age sex on_thyroxine query_on_thyroxine on_antithyroid_medication sick pregnant "
    "thyroid_surgery I131_treatment query_hypothyroid query_hyperthyroid lithium goitre "
    "tumor hypopituitary psych TSH_measured TSH T3_measured T3 TT4_measured TT4 "
    "T4U_measured T4U FTI_measured FTI TBG_measured TBG referral_source cls"
).split()
LABS = ["TSH", "T3", "TT4", "T4U", "FTI"]
MEASURED = [f"{c}_measured" for c in LABS]
CLINICAL = COLUMNS[2:16]  # 14 ikili klinik bayrak
NUMERIC = ["age"] + LABS
BINARY = CLINICAL + MEASURED
CATEG = ["sex", "referral_source"]
FEATURES = NUMERIC + BINARY + CATEG
DISCRETE = BINARY + CATEG  # SMOTENC ve CTGAN için kesikli sütunlar


# ---------------------------------------------------------------- veri
def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_raw():
    for name, digest in SHA256.items():
        got = sha256(RAW / name)
        if got != digest:
            raise SystemExit(f"SHA-256 uyuşmuyor: {name} {got}")


def load_data():
    """Ham veri + önceden tanımlı, veriden istatistik öğrenmeyen temizlik."""
    verify_raw()
    frames = [pd.read_csv(RAW / f"allhypo.{s}", header=None, names=COLUMNS, na_values="?")
              for s in ("data", "test")]
    d = pd.concat(frames, ignore_index=True)
    d["subtype"] = d.cls.str.split("|").str[0].str.rstrip(".")
    d["y"] = (d.subtype != "negative").astype(int)
    d = d.drop(columns=["cls", "TBG", "TBG_measured"])  # TBG tümüyle eksik
    d.loc[d.age > 100, "age"] = np.nan                   # imkânsız yaş = 455
    d["sex"] = d.sex.fillna("U")
    for c in BINARY:
        d[c] = (d[c] == "t").astype(int)
    for c in LABS:
        d[c] = np.log1p(d[c])                            # sabit dönüşüm
    return d


def make_groups(d):
    """Öznitelik vektörü aynı olan kayıtlar aynı grup."""
    return d[FEATURES].astype(str).agg("|".join, axis=1).factorize()[0]


def split(d, seed):
    """%60/20/20 tabakalı + gruplu bölme. İndeks dizileri döner."""
    y, g = d.y.values, make_groups(d)
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    dev, test = next(outer.split(d, y, g))
    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
    tr, va = next(inner.split(d.iloc[dev], y[dev], g[dev]))
    return dev[tr], dev[va], test


# ---------------------------------------------------------- ön işleme
class Prep:
    """Yalnızca orijinal eğitim kümesinde öğrenilir: medyan doldurma, ölçekleme, one-hot."""

    def fit(self, X):
        self.medians = X[NUMERIC].median()
        Xi = self.impute(X)
        self.ct = ColumnTransformer([
            ("num", StandardScaler(), NUMERIC),
            ("bin", "passthrough", BINARY),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEG),
        ]).fit(Xi)
        return self

    def impute(self, X):
        X = X[FEATURES].copy()
        X[NUMERIC] = X[NUMERIC].fillna(self.medians)
        return X

    def transform(self, Xi):
        return self.ct.transform(Xi[FEATURES])


# ---------------------------------------------------------- dengeleme
BALANCE_CONFIGS = (
    [("Orijinal", {})]
    + [("RAÖ", {"ratio": r}) for r in (0.5, 1.0)]
    + [("SMOTENC", {"ratio": r}) for r in (0.5, 1.0)]
    + [("CTGAN", {"epochs": e, "ratio": r}) for e in (1000, 3000) for r in (0.5, 1.0)]
)
METHODS = ["Orijinal", "RAÖ", "SMOTENC", "CTGAN"]


def bal_name(method, p):
    if method == "Orijinal":
        return "Orijinal"
    if method == "CTGAN":
        return f"CTGAN ({p['epochs']}; {p['ratio']})"
    return f"{method} ({p['ratio']})"


def bal_key(method, p):
    """Dosya adı olarak kullanılan ASCII anahtar."""
    base = {"Orijinal": "orig", "RAÖ": "ros", "SMOTENC": "smotenc", "CTGAN": "ctgan"}[method]
    return "_".join([base] + [str(p[k]) for k in ("epochs", "ratio") if k in p])


def n_synthetic(y, ratio):
    n_neg, n_pos = (y == 0).sum(), (y == 1).sum()
    return max(0, int(round(ratio * n_neg)) - n_pos)


def oversample(method, p, Xi, y, seed, ctgan_cache=None):
    """Yalnızca eğitim kümesine uygulanır; yalnızca sentetik/çoğaltılmış pozitifleri döndürür."""
    if method == "Orijinal":
        return Xi.iloc[:0].copy()
    n = n_synthetic(y, p["ratio"])
    if method == "RAÖ":
        rng = np.random.default_rng(seed)
        pos = Xi[y == 1]
        return pos.iloc[rng.integers(0, len(pos), n)].reset_index(drop=True)
    if method == "SMOTENC":
        from imblearn.over_sampling import SMOTENC
        sm = SMOTENC(categorical_features=DISCRETE, k_neighbors=5,
                     sampling_strategy=p["ratio"], random_state=seed)
        Xr, yr = sm.fit_resample(Xi, y)
        syn = Xr.iloc[len(Xi):].reset_index(drop=True)
        assert len(syn) == n and (yr[len(Xi):] == 1).all()
        return syn[FEATURES]
    if method == "CTGAN":
        model = ctgan_cache[p["epochs"]]
        return sample_ctgan(model, n, seed)
    raise ValueError(method)


def train_ctgan(pos, epochs, seed):
    import torch
    from ctgan import CTGAN
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = CTGAN(epochs=epochs, batch_size=100, enable_gpu=False)
    m.set_random_state(seed)
    m.fit(pos[FEATURES].reset_index(drop=True), discrete_columns=DISCRETE)
    return m


def sample_ctgan(model, n, seed):
    model.set_random_state(seed)
    s = model.sample(n)[FEATURES]
    for c in BINARY:
        s[c] = s[c].astype(int)
    return s.reset_index(drop=True)


# ------------------------------------------------------------ modeller
MODEL_CONFIGS = (
    [("LR", {"C": c}) for c in (0.01, 0.1, 1, 10)]
    + [("RF", {"max_depth": d, "min_samples_leaf": l}) for d in (None, 10) for l in (1, 5)]
    + [("MLP", {"hidden_layer_sizes": h, "alpha": a}) for h in ((32,), (64, 32)) for a in (1e-4, 1e-2)]
)
FAMILIES = ["LR", "RF", "MLP"]


def make_model(family, p, seed):
    if family == "LR":
        return LogisticRegression(C=p["C"], max_iter=5000)
    if family == "RF":
        return RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1, **p)
    if family == "MLP":
        return MLPClassifier(max_iter=1000, random_state=seed, **p)
    raise ValueError(family)


def model_name(family, p):
    return f"{family} " + ", ".join(f"{k}={v}" for k, v in p.items())


# -------------------------------------------------------------- ölçütler
def f1_threshold(y, prob):
    """Doğrulamada F1'i en büyük yapan eşik; eşitlikte daha düşük eşik."""
    prec, rec, thr = precision_recall_curve(y, prob)
    prec, rec = prec[:-1], rec[:-1]
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
    best = np.flatnonzero(np.isclose(f1, f1.max(), rtol=0, atol=1e-12))
    return float(thr[best].min())


def metrics(y, prob, thr):
    pred = (prob >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    rec = tp / max(tp + fn, 1); prec = tp / max(tp + fp, 1)
    return {
        "pr_auc": float(average_precision_score(y, prob)),
        "recall": rec, "precision": prec, "specificity": tn / max(tn + fp, 1),
        "f1": 2 * prec * rec / max(prec + rec, 1e-12),
        "brier": float(np.mean((prob - y) ** 2)), "fn": fn, "fp": fp,
    }


def select(rows):
    """Seçim kuralı: PR-AUC (3 ondalık) > duyarlılık > F1 > daha az sentetik kayıt."""
    key = lambda r: (-round(r["val_pr_auc"], 3), -round(r["val_recall"], 3),
                     -round(r["val_f1"], 3), r["n_syn"], r["config_id"])
    return sorted(rows, key=key)[0]


def strat_boot_idx(y, rng, n=N_BOOT):
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    for _ in range(n):
        yield np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])


def boot_ci(y, prob, seed, fn=average_precision_score):
    rng = np.random.default_rng(seed)
    vals = [fn(y[i], prob[i]) for i in strat_boot_idx(y, rng)]
    return np.percentile(vals, [2.5, 97.5])


def paired_boot_diff(y, pa, pb, seed):
    """AP(a) − AP(b) için eşleştirilmiş tabakalı bootstrap %95 GA."""
    rng = np.random.default_rng(seed)
    vals = [average_precision_score(y[i], pa[i]) - average_precision_score(y[i], pb[i])
            for i in strat_boot_idx(y, rng)]
    return np.percentile(vals, [2.5, 97.5])


# ------------------------------------------------ s1 çıktılarını yükleme
def seed_dir(seed):
    return S1_DIR / f"seed_{seed}"


def load_seed(seed):
    sd = seed_dir(seed)
    idx = np.load(sd / "split.npz")
    configs = pd.read_csv(sd / "configs.csv", float_precision="round_trip")
    return idx, configs


def train_matrix(d, idx, bal_key, seed):
    """Dondurulmuş sentetik kayıtlarla eğitim matrisini yeniden kurar."""
    tr = idx["train"]
    prep = Prep().fit(d.iloc[tr])
    Xi = prep.impute(d.iloc[tr])
    y = d.y.values[tr]
    syn_path = seed_dir(seed) / "synthetic" / f"{bal_key}.csv"
    syn = pd.read_csv(syn_path, float_precision="round_trip") if syn_path.exists() else Xi.iloc[:0]
    Xb = pd.concat([Xi, syn[FEATURES]], ignore_index=True)
    yb = np.concatenate([y, np.ones(len(syn), int)])
    return prep, prep.transform(Xb), yb


def save_table(df, name):
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / f"{name}.csv", index=False)


def dump_json(obj, path):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2))
