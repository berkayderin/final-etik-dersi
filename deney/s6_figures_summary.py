"""s6: Şekiller (4.1–4.6), ortam bilgisi ve sonuç özeti."""
import json
import platform
from importlib.metadata import version

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, MaxNLocator, ScalarFormatter
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve

from common import FAMILIES, FIGURES, METHODS, RESULTS, SEEDS, TABLES

COLORS = {"Orijinal": "#4c4c4c", "RAÖ": "#1f77b4", "SMOTENC": "#2ca02c", "CTGAN": "#d62728"}
plt.rcParams.update({"font.size": 9, "savefig.dpi": 200, "savefig.bbox": "tight"})


class CommaFormatter(ScalarFormatter):
    """Matplotlib'in olağan biçimi, ondalık ayırıcı virgül."""

    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace(".", ",")


def finish(fig, name):
    """Sayısal eksenlerde Türkçe ondalık virgül ve seyrek işaretlerle kaydeder."""
    for ax in fig.axes:
        for axis, n in ((ax.xaxis, 4), (ax.yaxis, 6)):
            if isinstance(axis.get_major_locator(), FixedLocator):
                continue  # kategorik eksen (yöntem / tohum adları)
            axis.set_major_locator(MaxNLocator(n))
            axis.set_major_formatter(CommaFormatter(useOffset=False))
    fig.savefig(FIGURES / f"{name}.png")


def t(name):
    return pd.read_csv(TABLES / f"{name}.csv")


def fig_val_pr_auc():
    c = t("s2_cell_selections")
    fig, axes = plt.subplots(1, 3, figsize=(9, 3), sharey=False)
    for ax, fam in zip(axes, FAMILIES):
        for i, m in enumerate(METHODS):
            v = c[(c.family == fam) & (c.method == m)].val_pr_auc
            ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, s=10,
                       color=COLORS[m], alpha=0.5)
            ax.errorbar(i + 0.25, v.mean(), v.std(ddof=1), fmt="D", color=COLORS[m], capsize=3)
        ax.set_xticks(range(4), METHODS)
        ax.set_title(fam)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Doğrulama PR-AUC")
    finish(fig, "sekil_4_1_val_pr_auc")


def fig_tradeoff():
    q = t("s2_q3_recall_precision")
    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    for ax, fam in zip(axes, FAMILIES):
        for r in q[q.family == fam].itertuples():
            ax.annotate("", (r.val_recall, r.val_precision), (r.val_recall_05, r.val_precision_05),
                        arrowprops={"arrowstyle": "->", "color": COLORS[r.method]})
            ax.scatter(r.val_recall_05, r.val_precision_05, facecolors="none",
                       edgecolors=COLORS[r.method], s=30)
            ax.scatter(r.val_recall, r.val_precision, color=COLORS[r.method], s=30, label=r.method)
        ax.set_title(fam)
        ax.set_xlabel("Duyarlılık")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Kesinlik")
    axes[-1].legend(fontsize=7)
    finish(fig, "sekil_4_2_tradeoff")


def fig_calibration():
    p = np.load(RESULTS / "s3" / "test_probs_42.npz")
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot([0, 1], [0, 1], ":", color="grey")
    for m in METHODS:
        pt, pp = calibration_curve(p["y"], p[f"LR__{m}"], n_bins=10, strategy="uniform")
        ax.plot(pp, pt, "o-", ms=3, color=COLORS[m], label=f"LR + {m}")
    ax.set_xlabel("Tahmin edilen olasılık")
    ax.set_ylabel("Gözlenen pozitif oranı")
    ax.legend(fontsize=7)
    finish(fig, "sekil_4_3_calibration")


def fig_pr_curves():
    p = np.load(RESULTS / "s3" / "test_probs_42.npz")
    fig, axes = plt.subplots(1, 3, figsize=(9, 3), sharey=True)
    for ax, fam in zip(axes, FAMILIES):
        for m in METHODS:
            pr, rc, _ = precision_recall_curve(p["y"], p[f"{fam}__{m}"])
            ax.plot(rc, pr, color=COLORS[m], label=m, lw=1.2)
        ax.axhline(p["y"].mean(), ls=":", color="grey")
        ax.set_title(fam)
        ax.set_xlabel("Duyarlılık")
    axes[0].set_ylabel("Kesinlik")
    axes[-1].legend(fontsize=7)
    finish(fig, "sekil_4_4_pr_curves")


def fig_dcr():
    z = np.load(RESULTS / "s4" / "dcr_seed42.npz")
    fig, ax = plt.subplots(figsize=(5, 3.2))
    colors = {"RAÖ": COLORS["RAÖ"], "SMOTENC": COLORS["SMOTENC"],
              "CTGAN_(1000)": COLORS["CTGAN"], "CTGAN_(3000)": "#ff9896"}
    for k in z.files:
        x = np.sort(z[k])
        ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", label=k.replace("_", " "),
                color=colors.get(k, "black"), ls="--" if k == "Referans" else "-")
    ax.set_xlabel("En yakın gerçek eğitim kaydına Gower uzaklığı (DCR)")
    ax.set_ylabel("Birikimli oran")
    ax.set_xlim(0, np.percentile(np.concatenate([z[k] for k in z.files]), 99))
    ax.legend(fontsize=7)
    finish(fig, "sekil_4_5_dcr")


def fig_q6():
    q = t("s5_q6_demo")
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    x = np.arange(len(q))
    ax.scatter(x - 0.15, q.A_on_A, marker="v", color="#d62728", label="Test-A'da seçilip A'da raporlanan")
    ax.scatter(x, q.A_on_B, marker="o", color="#1f77b4", label="Aynı modelin bağımsız B yarısındaki değeri")
    ax.scatter(x + 0.15, q.val_selected_on_B, marker="x", color="#4c4c4c", label="Doğrulamada seçilen modelin B değeri")
    for i in x:
        ax.plot([i - 0.15, i], [q.A_on_A[i], q.A_on_B[i]], color="grey", lw=0.8)
    ax.set_xticks(x, [f"tohum {s}" for s in q.seed])
    ax.set_ylabel("PR-AUC")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    ax.grid(axis="y", alpha=0.3)
    finish(fig, "sekil_4_6_q6")


def environment():
    pkgs = ["scikit-learn", "imbalanced-learn", "ctgan", "torch", "numpy", "pandas", "scipy", "matplotlib"]
    env = {"python": platform.python_version(), "platform": platform.platform(),
           "packages": {p: version(p) for p in pkgs}, "seeds": SEEDS}
    (RESULTS / "environment.json").write_text(json.dumps(env, indent=2))


def summary():
    f = t("s3_final_models")
    q1, q4, q5, q6 = t("s2_q1_validation_pr_auc"), t("s3_q4_summary"), t("s4_q5_audit"), t("s5_q6_demo")
    lines = ["# Sonuç özeti", "",
             f"Nihai modeller: {', '.join(f.balance + ' / ' + f.model.str.split().str[0])}",
             f"Test PR-AUC {f.test_pr_auc.mean():.3f} ± {f.test_pr_auc.std(ddof=1):.3f}; "
             f"duyarlılık {f.test_recall.mean():.3f} ± {f.test_recall.std(ddof=1):.3f}; "
             f"kesinlik {f.test_precision.mean():.3f}; özgüllük {f.test_specificity.mean():.3f}",
             "", "## S1 doğrulama PR-AUC", q1.round(3).to_markdown(index=False),
             "", "## S4 test farkları (RAÖ'ye göre)", q4.round(3).to_markdown(index=False),
             "", "## S5 sentetik denetim", q5.round(3).to_markdown(index=False),
             "", "## S6 gösterim", q6.round(4).to_markdown(index=False)]
    (RESULTS / "summary.md").write_text("\n".join(lines))


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    for fn in (fig_val_pr_auc, fig_tradeoff, fig_calibration, fig_pr_curves, fig_dcr, fig_q6):
        fn()
        plt.close("all")
    environment()
    summary()
    print((RESULTS / "summary.md").read_text())


if __name__ == "__main__":
    main()
