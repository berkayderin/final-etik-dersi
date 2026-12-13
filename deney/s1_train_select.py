"""s1: Tüm yapılandırmaları eğitir, doğrulamada puanlar ve seçimleri dondurur.

Bu betik test kümesinin yalnızca indekslerini kaydeder; test kayıtlarıyla hiçbir
model puanlanmaz.
"""
import json
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from common import (BALANCE_CONFIGS, FAMILIES, METHODS, MODEL_CONFIGS, SEEDS, Prep,
                    bal_key, bal_name, dump_json, f1_threshold, load_data, make_model,
                    metrics, model_name, n_synthetic, oversample, seed_dir, select, split,
                    train_ctgan)


def run_seed(seed):
    t0 = time.time()
    d = load_data()
    sd = seed_dir(seed)
    (sd / "synthetic").mkdir(parents=True, exist_ok=True)
    tr, va, te = split(d, seed)
    np.savez(sd / "split.npz", train=tr, val=va, test=te)

    prep = Prep().fit(d.iloc[tr])
    Xi_tr, y_tr = prep.impute(d.iloc[tr]), d.y.values[tr]
    X_va, y_va = prep.transform(prep.impute(d.iloc[va])), d.y.values[va]

    ctgan = {e: train_ctgan(Xi_tr[y_tr == 1], e, seed) for e in (1000, 3000)}

    rows, probs, cid = [], [], 0
    for method, bp in BALANCE_CONFIGS:
        syn = oversample(method, bp, Xi_tr, y_tr, seed, ctgan)
        key = bal_key(method, bp)
        if len(syn):
            syn.to_csv(sd / "synthetic" / f"{key}.csv", index=False, float_format="%.17g")
        Xb = prep.transform(pd.concat([Xi_tr, syn], ignore_index=True))
        yb = np.concatenate([y_tr, np.ones(len(syn), int)])
        for family, mp in MODEL_CONFIGS:
            m = make_model(family, mp, seed).fit(Xb, yb)
            p = m.predict_proba(X_va)[:, 1]
            thr = f1_threshold(y_va, p)
            tuned, half = metrics(y_va, p, thr), metrics(y_va, p, 0.5)
            rows.append({
                "config_id": cid, "method": method, "balance": bal_name(method, bp),
                "bal_key": key, "bal_params": json.dumps(bp), "family": family,
                "model": model_name(family, mp), "model_params": json.dumps(mp),
                "n_syn": len(syn), "threshold": thr,
                **{f"val_{k}": v for k, v in tuned.items()},
                "val_recall_05": half["recall"], "val_precision_05": half["precision"],
            })
            probs.append(p)
            cid += 1
    cfg = pd.DataFrame(rows)
    cfg.to_csv(sd / "configs.csv", index=False, float_format="%.17g")
    np.save(sd / "val_probs.npy", np.array(probs))

    recs = cfg.to_dict("records")
    sel = {"cells": {}, "final": int(select(recs)["config_id"])}
    for fam in FAMILIES:
        for meth in METHODS:
            cell = [r for r in recs if r["family"] == fam and r["method"] == meth]
            sel["cells"][f"{fam}|{meth}"] = int(select(cell)["config_id"])
    dump_json(sel, sd / "selections.json")
    print(f"tohum {seed}: {len(cfg)} yapılandırma, {time.time() - t0:.0f} sn; "
          f"nihai = {cfg.loc[sel['final'], 'balance']} / {cfg.loc[sel['final'], 'model']}",
          flush=True)


def main():
    seeds = [int(s) for s in sys.argv[1:]] or SEEDS
    with Pool(len(seeds)) as pool:
        pool.map(run_seed, seeds)


if __name__ == "__main__":
    main()
