"""Pilot (Bölüm 3.4): CTGAN tüm eğitim kümesinde sınıf sütunuyla birlikte eğitilir (300 dönem).

Üretilen kayıtlardan yalnızca pozitif olanlar tutulur (ret örneklemesi). Yalnızca
doğrulama kümesi kullanılır; test kümesine bakılmaz. Sonuç results/pilot/ altına yazılır.
"""
import json

import numpy as np
import pandas as pd
import torch
from ctgan import CTGAN

from common import (DISCRETE, FAMILIES, FEATURES, MODEL_CONFIGS, RESULTS, BINARY, Prep,
                    load_data, make_model, metrics, n_synthetic, split)

SEED, EPOCHS, RATIO = 42, 300, 1.0


def main():
    d = load_data()
    tr, va, _ = split(d, SEED)
    prep = Prep().fit(d.iloc[tr])
    Xi, y = prep.impute(d.iloc[tr]), d.y.values[tr]
    X_va, y_va = prep.transform(prep.impute(d.iloc[va])), d.y.values[va]

    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    m = CTGAN(epochs=EPOCHS, batch_size=100, enable_gpu=False)
    m.set_random_state(SEED)
    m.fit(Xi.assign(y=y), discrete_columns=DISCRETE + ["y"])

    need, kept, drawn = n_synthetic(y, RATIO), [], 0
    while sum(len(k) for k in kept) < need and drawn < 2_000_000:
        s = m.sample(20_000)
        drawn += len(s)
        kept.append(s[s.y == 1])
    pos = pd.concat(kept, ignore_index=True)
    pos_rate = len(pos) / drawn
    syn = pos.iloc[:need][FEATURES].copy()
    for c in BINARY:
        syn[c] = syn[c].astype(int)

    Xb = prep.transform(pd.concat([Xi, syn], ignore_index=True))
    yb = np.concatenate([y, np.ones(len(syn), int)])
    best = {}
    for family, mp in MODEL_CONFIGS:
        p = make_model(family, mp, SEED).fit(Xb, yb).predict_proba(X_va)[:, 1]
        best[family] = max(best.get(family, 0), metrics(y_va, p, 0.5)["pr_auc"])
    out = {"seed": SEED, "epochs": EPOCHS, "ratio": RATIO, "sampled": drawn,
           "positive_rate": pos_rate, "val_pr_auc_best": {f: best[f] for f in FAMILIES}}
    (RESULTS / "pilot").mkdir(parents=True, exist_ok=True)
    (RESULTS / "pilot" / "pilot_ctgan_conditional.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
