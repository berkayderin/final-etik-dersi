"""s2: Doğrulama analizleri (S1–S3). Test kümesi kullanılmaz."""
import json
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from common import (FAMILIES, METHODS, SEEDS, load_data, load_seed, paired_boot_diff,
                    save_table, seed_dir, select)


def main():
    d = load_data()
    cell_rows, sign_rows, best_rows, tau_rows, ratio_rows = [], [], [], [], []
    for seed in SEEDS:
        idx, cfg = load_seed(seed)
        probs = np.load(seed_dir(seed) / "val_probs.npy")
        sel = json.loads((seed_dir(seed) / "selections.json").read_text())
        y_va = d.y.values[idx["val"]]
        for key, cid in sel["cells"].items():
            fam, meth = key.split("|")
            r = cfg.loc[cid]
            cell_rows.append({"seed": seed, "family": fam, "method": meth, "config_id": cid,
                              "balance": r.balance, "model": r.model, "threshold": r.threshold,
                              "val_pr_auc": r.val_pr_auc, "val_recall": r.val_recall,
                              "val_precision": r.val_precision, "val_f1": r.val_f1,
                              "val_recall_05": r.val_recall_05,
                              "val_precision_05": r.val_precision_05})
        # S1: Orijinal'e göre eşleştirilmiş bootstrap
        for fam in FAMILIES:
            base = sel["cells"][f"{fam}|Orijinal"]
            for meth in METHODS[1:]:
                cid = sel["cells"][f"{fam}|{meth}"]
                lo, hi = paired_boot_diff(y_va, probs[cid], probs[base], seed)
                sign_rows.append({"seed": seed, "family": fam, "method": meth,
                                  "diff": cfg.val_pr_auc[cid] - cfg.val_pr_auc[base],
                                  "ci_lo": lo, "ci_hi": hi})
        # S2: aile başına en iyi yöntem ve yöntem sıralamalarının Kendall τ'su
        ranks = {}
        for fam in FAMILIES:
            cells = [cfg.loc[sel["cells"][f"{fam}|{m}"]].to_dict() for m in METHODS]
            best_rows.append({"seed": seed, "family": fam, "best_method": select(cells)["method"]})
            ranks[fam] = [c["val_pr_auc"] for c in cells]
        for a, b in combinations(FAMILIES, 2):
            tau_rows.append({"seed": seed, "pair": f"{a}–{b}",
                             "tau": kendalltau(ranks[a], ranks[b]).statistic})
        # S3 ayrıntısı: oran başına 0,5 eşiğinde duyarlılık/kesinlik
        for fam in FAMILIES:
            for meth in ("RAÖ", "SMOTENC"):
                for ratio in (0.5, 1.0):
                    sub = cfg[(cfg.family == fam) & (cfg.method == meth) &
                              (cfg.bal_params.map(lambda s: json.loads(s).get("ratio")) == ratio)]
                    r = select(sub.to_dict("records"))
                    ratio_rows.append({"seed": seed, "family": fam, "method": meth,
                                       "ratio": ratio, "val_recall_05": r["val_recall_05"],
                                       "val_precision_05": r["val_precision_05"]})

    cells = pd.DataFrame(cell_rows)
    save_table(cells, "s2_cell_selections")
    signs = pd.DataFrame(sign_rows)
    save_table(signs, "s2_q1_paired_bootstrap")

    # Çizelge 4.1 (doğrulama sütunları)
    out = []
    for fam in FAMILIES:
        base = cells[(cells.family == fam) & (cells.method == "Orijinal")].set_index("seed")
        for meth in METHODS:
            c = cells[(cells.family == fam) & (cells.method == meth)].set_index("seed")
            row = {"family": fam, "method": meth, "val_pr_auc_mean": c.val_pr_auc.mean(),
                   "val_pr_auc_sd": c.val_pr_auc.std(ddof=1)}
            if meth != "Orijinal":
                s = signs[(signs.family == fam) & (signs.method == meth)]
                row.update(diff=(c.val_pr_auc - base.val_pr_auc).mean(),
                           n_higher=int((s["diff"] > 0).sum()),
                           n_ci_pos=int((s.ci_lo > 0).sum()), n_ci_neg=int((s.ci_hi < 0).sum()))
            out.append(row)
    save_table(pd.DataFrame(out), "s2_q1_validation_pr_auc")

    best = pd.DataFrame(best_rows)
    save_table(best, "s2_q2_best_method")
    save_table(pd.DataFrame(tau_rows).groupby("pair", as_index=False).tau.mean(), "s2_q2_kendall_tau")

    q3 = cells.groupby(["family", "method"], sort=False)[
        ["val_recall_05", "val_precision_05", "val_recall", "val_precision", "threshold"]].mean()
    save_table(q3.reset_index(), "s2_q3_recall_precision")
    save_table(pd.DataFrame(ratio_rows).groupby(["family", "method", "ratio"], as_index=False)[
        ["val_recall_05", "val_precision_05"]].mean(), "s2_q3_by_ratio")
    print(pd.DataFrame(out).round(3).to_string())
    print(q3.round(3).to_string())


if __name__ == "__main__":
    main()
