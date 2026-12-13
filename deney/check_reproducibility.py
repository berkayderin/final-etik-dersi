"""İki tam çalıştırmanın tablolarını karşılaştırır. Kullanım: python check_reproducibility.py results results_run2"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main(a, b):
    a, b = Path(a), Path(b)
    lines, n_same, worst = [], 0, 0.0
    files = sorted(p.name for p in (a / "tables").glob("*.csv"))
    for name in files:
        x, y = pd.read_csv(a / "tables" / name), pd.read_csv(b / "tables" / name)
        if x.shape != y.shape or list(x.columns) != list(y.columns):
            lines.append(f"{name}: BİÇİM FARKLI")
            continue
        num = x.select_dtypes("number").columns
        diff = float(np.nanmax(np.abs(x[num].to_numpy(float) - y[num].to_numpy(float)), initial=0))
        text_same = x.drop(columns=num).astype(str).equals(y.drop(columns=num).astype(str))
        same = text_same and diff < 1e-12
        n_same += same
        worst = max(worst, diff)
        lines.append(f"{name}: {'AYNI' if same else 'FARKLI'} (en büyük sayısal fark {diff:.2e})")
    lines.append(f"\n{n_same}/{len(files)} tablo aynı; en büyük fark {worst:.2e}")
    report = "\n".join(lines)
    (a / "reproducibility_check.txt").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main(*sys.argv[1:3])
