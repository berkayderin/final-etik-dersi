"""s3: Dondurulmuş seçimleri test kümesinde bir kez değerlendirir.

Her model, s1'de kaydedilen eğitim kaydı ve sentetik kayıtlarla yeniden eğitilir.
Yeniden eğitilen model doğrulamada aynı eşiği ve PR-AUC'yi üretmezse betik durur.
"""
import json

import numpy as np
import pandas as pd

from common import (FAMILIES, METHODS, RESULTS, SEEDS, boot_ci, f1_threshold, load_data,
                    load_seed, make_model, metrics, paired_boot_diff, save_table, seed_dir,
                    train_matrix)


def age_group(a):
    return np.where(np.isnan(a), "bilinmiyor", np.where(a < 40, "<40", np.where(a < 65, "40–64", "≥65")))


def main():
    d = load_data()
    out_dir = RESULTS / "s3"
    out_dir.mkdir(parents=True, exist_ok=True)
    age_raw = d.age.values
    cell_rows, final_rows, diff_rows, sub_rows = [], [], [], []
    for seed in SEEDS:
        idx, cfg = load_seed(seed)
        sel = json.loads((seed_dir(seed) / "selections.json").read_text())
        va, te = idx["val"], idx["test"]
        y_va, y_te = d.y.values[va], d.y.values[te]
        test_probs = {}
        for key, cid in sel["cells"].items():
            fam, meth = key.split("|")
            r = cfg.loc[cid]
            prep, X, y = train_matrix(d, idx, r.bal_key, seed)
            m = make_model(r.family, json.loads(r.model_params, object_hook=_tuples), seed).fit(X, y)
            p_va = m.predict_proba(prep.transform(prep.impute(d.iloc[va])))[:, 1]
            if f1_threshold(y_va, p_va) != r.threshold or \
                    not np.isclose(metrics(y_va, p_va, 0.5)["pr_auc"], r.val_pr_auc, atol=1e-12):
                raise SystemExit(f"Yeniden üretim hatası: tohum {seed}, yapılandırma {cid}")
            p_te = m.predict_proba(prep.transform(prep.impute(d.iloc[te])))[:, 1]
            test_probs[key] = p_te
            mt = metrics(y_te, p_te, r.threshold)
            cell_rows.append({"seed": seed, "family": fam, "method": meth, "config_id": cid,
                              "balance": r.balance, "val_pr_auc": r.val_pr_auc,
                              **{f"test_{k}": v for k, v in mt.items()}})
            if cid == sel["final"]:
                lo, hi = boot_ci(y_te, p_te, seed)
                rlo, rhi = boot_ci(y_te, p_te, seed,
                                   fn=lambda yy, pp: ((pp >= r.threshold) & (yy == 1)).sum() / (yy == 1).sum())
                final_rows.append({"seed": seed, "balance": r.balance, "model": r.model,
                                   "threshold": r.threshold, "val_pr_auc": r.val_pr_auc,
                                   **{f"test_{k}": v for k, v in mt.items()},
                                   "pr_auc_lo": lo, "pr_auc_hi": hi, "recall_lo": rlo, "recall_hi": rhi})
                pred = p_te >= r.threshold
                pos = y_te == 1
                groups = {"cinsiyet": d.sex.values[te], "yaş": age_group(age_raw[te]),
                          "alt tip": d.subtype.values[te]}
                for gname, g in groups.items():
                    for level in np.unique(g):
                        mask = pos & (g == level)
                        if mask.sum():
                            sub_rows.append({"seed": seed, "group": gname, "level": level,
                                             "n_pos": int(mask.sum()),
                                             "recall": float(pred[mask].mean())})
        np.savez(out_dir / f"test_probs_{seed}.npz", y=y_te,
                 **{k.replace("|", "__"): v for k, v in test_probs.items()})
        for fam in FAMILIES:
            ref = test_probs[f"{fam}|RAÖ"]
            for meth in ("SMOTENC", "CTGAN", "Orijinal"):
                p = test_probs[f"{fam}|{meth}"]
                lo, hi = paired_boot_diff(y_te, p, ref, seed)
                diff = metrics(y_te, p, 0.5)["pr_auc"] - metrics(y_te, ref, 0.5)["pr_auc"]
                diff_rows.append({"seed": seed, "family": fam, "method": meth,
                                  "diff": diff, "ci_lo": lo, "ci_hi": hi})

    cells = pd.DataFrame(cell_rows)
    cells["val_minus_test"] = cells.val_pr_auc - cells.test_pr_auc
    save_table(cells, "s3_cell_test")
    agg = cells.groupby(["family", "method"], sort=False)[
        ["test_pr_auc", "val_minus_test", "test_brier"]].mean().reset_index()
    save_table(agg, "s3_q1_test_columns")

    final = pd.DataFrame(final_rows)
    save_table(final, "s3_final_models")

    diffs = pd.DataFrame(diff_rows)
    save_table(diffs, "s3_q4_paired_vs_ros")
    q4 = diffs.groupby(["family", "method"], sort=False).agg(
        diff=("diff", "mean"), n_pos=("diff", lambda s: int((s > 0).sum())),
        n_ci_pos=("ci_lo", lambda s: int((s > 0).sum())),
        n_ci_neg=("ci_hi", lambda s: int((s < 0).sum()))).reset_index()
    save_table(q4, "s3_q4_summary")

    subs = pd.DataFrame(sub_rows)
    save_table(subs, "s3_subgroups")
    save_table(subs.groupby(["group", "level"]).agg(
        recall_min=("recall", "min"), recall_max=("recall", "max"),
        n_pos_min=("n_pos", "min"), n_pos_max=("n_pos", "max"),
        n_seeds=("seed", "count")).reset_index(), "s3_subgroups_summary")

    print(agg.round(3).to_string())
    print(final.round(3).to_string())
    print(q4.round(3).to_string())


def _tuples(obj):
    if "hidden_layer_sizes" in obj:
        obj["hidden_layer_sizes"] = tuple(obj["hidden_layer_sizes"])
    return obj


if __name__ == "__main__":
    main()
