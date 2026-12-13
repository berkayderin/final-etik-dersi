"""s5: GÖSTERİM — test kümesine bakarak seçimin etkisi (S6).

Bu betiğin çıktıları nihai seçimi ETKİLEMEZ; seçimler s1'de dondurulmuştur.
"""
import json
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

from common import (SEEDS, load_data, load_seed, make_model, save_table, seed_dir,
                    train_matrix)
from s3_test_eval import _tuples


def score_all(seed):
    d = load_data()
    idx, cfg = load_seed(seed)
    te = idx["test"]
    y_te = d.y.values[te]
    probs, cache = [], {}
    for r in cfg.itertuples():
        if r.bal_key not in cache:
            cache = {r.bal_key: train_matrix(d, idx, r.bal_key, seed)}
        prep, X, y = cache[r.bal_key]
        m = make_model(r.family, json.loads(r.model_params, object_hook=_tuples), seed).fit(X, y)
        probs.append(m.predict_proba(prep.transform(prep.impute(d.iloc[te])))[:, 1])
    return seed, y_te, np.array(probs)


def pick(cfg, ap):
    """s1 ile aynı kural, ancak verilen PR-AUC dizisiyle (birincil ölçüt) ve sentetik kayıt sayısıyla."""
    order = sorted(range(len(cfg)), key=lambda i: (-round(ap[i], 3), cfg.n_syn[i], i))
    return order[0]


def main():
    with Pool(len(SEEDS)) as pool:
        results = pool.map(score_all, SEEDS)
    rows, half_rows, all_rows = [], [], []
    for seed, y_te, probs in results:
        _, cfg = load_seed(seed)
        sel = json.loads((seed_dir(seed) / "selections.json").read_text())
        ap = np.array([average_precision_score(y_te, p) for p in probs])
        for i, a in enumerate(ap):
            all_rows.append({"seed": seed, "config_id": i, "val_pr_auc": cfg.val_pr_auc[i], "test_pr_auc": a})
        v, t = sel["final"], pick(cfg, ap)
        rows.append({"seed": seed,
                     "val_selected": f"{cfg.balance[v]} / {cfg.family[v]}", "val_selected_test": ap[v],
                     "test_selected": f"{cfg.balance[t]} / {cfg.family[t]}", "test_selected_test": ap[t],
                     "optimism": ap[t] - ap[v], "winner_changes": cfg.balance[t] != cfg.balance[v]
                     or cfg.model[t] != cfg.model[v],
                     "spearman": spearmanr(cfg.val_pr_auc, ap).statistic})
        # test yarıları: A'da seç, A ve B'de raporla
        rng = np.random.default_rng(seed)
        pos, neg = np.flatnonzero(y_te == 1), np.flatnonzero(y_te == 0)
        A = np.concatenate([rng.permutation(pos)[: len(pos) // 2], rng.permutation(neg)[: len(neg) // 2]])
        B = np.setdiff1d(np.arange(len(y_te)), A)
        apA = np.array([average_precision_score(y_te[A], p[A]) for p in probs])
        apB = np.array([average_precision_score(y_te[B], p[B]) for p in probs])
        a = pick(cfg, apA)
        half_rows.append({"seed": seed, "A_selected": f"{cfg.balance[a]} / {cfg.family[a]}",
                          "A_on_A": apA[a], "A_on_B": apB[a], "val_selected_on_B": apB[v],
                          "inflation": apA[a] - apB[a], "n_pos_A": int(y_te[A].sum()),
                          "n_pos_B": int(y_te[B].sum())})
    q6 = pd.DataFrame(rows).merge(pd.DataFrame(half_rows), on="seed")
    save_table(q6, "s5_q6_demo")
    save_table(pd.DataFrame(all_rows), "s5_q6_all_configs_test")
    print(q6.round(4).to_string())
    print("ortalama iyimserlik:", q6.optimism.mean().round(4), "A–B:", q6.inflation.mean().round(4),
          "Spearman:", q6.spearman.mean().round(3), "kazanan değişti:", int(q6.winner_changes.sum()))


if __name__ == "__main__":
    main()
