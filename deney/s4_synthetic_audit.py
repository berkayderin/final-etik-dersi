"""s4: Sentetik kayıt denetimi (S5): kopya oranı, Gower DCR, yedi kural, KS."""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from common import (BINARY, CATEG, LABS, NUMERIC, RESULTS, SEEDS, Prep, load_data,
                    load_seed, save_table, seed_dir)

AUDITED = {"RAÖ": "ros_1.0", "SMOTENC": "smotenc_1.0",
           "CTGAN (1000)": "ctgan_1000_1.0", "CTGAN (3000)": "ctgan_3000_1.0"}
RULES = ["neg_lab", "lab_out_of_range", "age_out_of_range", "male_pregnant",
         "unmeasured_value", "fti_mismatch", "pos_low_tsh"]


def gower_min(A, B, ranges):
    """A'nın her satırı için B'deki en yakın kayda Gower uzaklığı."""
    An, Bn = A[NUMERIC].to_numpy(float) / ranges, B[NUMERIC].to_numpy(float) / ranges
    Ac = A[BINARY + CATEG].astype(str).to_numpy()
    Bc = B[BINARY + CATEG].astype(str).to_numpy()
    k = len(NUMERIC) + Ac.shape[1]
    out = np.empty(len(A))
    for s in range(0, len(A), 256):
        num = np.abs(An[s:s + 256, None, :] - Bn[None, :, :]).sum(-1)
        cat = (Ac[s:s + 256, None, :] != Bc[None, :, :]).sum(-1)
        out[s:s + 256] = ((num + cat) / k).min(1)
    return out


def rule_flags(X, real_train, medians):
    raw = np.expm1(X[LABS])
    real_raw = np.expm1(real_train[LABS])
    f = pd.DataFrame(index=X.index)
    f["neg_lab"] = (raw < 0).any(axis=1)
    f["lab_out_of_range"] = ((raw < real_raw.min()) | (raw > real_raw.max())).any(axis=1)
    f["age_out_of_range"] = (X.age < 0) | (X.age > 100)
    f["male_pregnant"] = (X.sex == "M") & (X.pregnant == 1)
    f["unmeasured_value"] = np.column_stack([
        (X[f"{c}_measured"] == 0) & ~np.isclose(X[c], medians[c], rtol=0, atol=1e-9)
        for c in LABS]).any(axis=1)
    measured = (X[["TT4_measured", "T4U_measured", "FTI_measured"]] == 1).all(axis=1)
    ratio = raw.TT4 / raw.T4U.where(raw.T4U > 0)
    f["fti_mismatch"] = measured & ((raw.FTI - ratio).abs() / ratio > 0.25).fillna(True)
    f["pos_low_tsh"] = raw.TSH < 0.4
    f["any"] = f[RULES].any(axis=1)
    return f


def main():
    d = load_data()
    rows, dcr_curves = [], {}
    for seed in SEEDS:
        idx, _ = load_seed(seed)
        prep = Prep().fit(d.iloc[idx["train"]])
        real = prep.impute(d.iloc[idx["train"]]).reset_index(drop=True)
        y_tr = d.y.values[idx["train"]]
        real_pos = real[y_tr == 1].reset_index(drop=True)
        va_pos = prep.impute(d.iloc[idx["val"]][d.y.values[idx["val"]] == 1]).reset_index(drop=True)
        ranges = (real[NUMERIC].max() - real[NUMERIC].min()).to_numpy(float)
        ref = gower_min(va_pos, real, ranges)
        ref5 = np.percentile(ref, 5)
        real_keys = set(real.astype(str).agg("|".join, axis=1))
        rf = rule_flags(real_pos, real, prep.medians)
        rows.append({"seed": seed, "source": "Gerçek pozitifler", "median_dcr": np.median(ref),
                     **{r: rf[r].mean() for r in RULES + ["any"]}})
        if seed == 42:
            dcr_curves["Referans"] = ref
        for name, key in AUDITED.items():
            syn = pd.read_csv(seed_dir(seed) / "synthetic" / f"{key}.csv", float_precision="round_trip")
            syn[NUMERIC] = syn[NUMERIC].astype(float)
            dcr = gower_min(syn, real, ranges)
            copies = syn.astype(str).agg("|".join, axis=1).isin(real_keys).mean()
            sf = rule_flags(syn, real, prep.medians)
            ks = {f"ks_{c}": ks_2samp(syn[c], real_pos[c]).statistic for c in LABS}
            rows.append({"seed": seed, "source": name, "n": len(syn), "copy_rate": copies,
                         "median_dcr": np.median(dcr), "dcr_below_ref5": (dcr < ref5).mean(),
                         **{r: sf[r].mean() for r in RULES + ["any"]}, **ks})
            if seed == 42:
                dcr_curves[name] = dcr
    audit = pd.DataFrame(rows)
    save_table(audit, "s4_q5_audit_by_seed")
    summary = audit.groupby("source", sort=False).mean(numeric_only=True).drop(columns="seed")
    save_table(summary.reset_index(), "s4_q5_audit")
    out = RESULTS / "s4"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "dcr_seed42.npz", **{k.replace(" ", "_"): v for k, v in dcr_curves.items()})
    print(summary.round(3).T.to_string())


if __name__ == "__main__":
    main()
