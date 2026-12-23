"""Compare the coded data with the tables published by the DHS Program for the same surveys."""
import numpy as np, pandas as pd
import config as C
from pathlib import Path

d = pd.read_parquet(C.DATA / "women.parquet")
p = pd.read_csv(Path(__file__).with_name("published.csv")).set_index("file")
rows = []
for f, x in d.groupby("file"):
    w = x.dweight
    v = x.sv == 1
    r = dict(file=f, women=len(x), women_published=p.women[f], prevalence=100 * np.average(v, weights=w), prevalence_published=p.prevalence[f])
    for k, m in (("both", v & (x.sv_only == 0)), ("only", v & (x.sv_only == 1))):
        r[f"{k}_n"], r[f"{k}_n_published"] = int(m.sum()), p[f"{k}_n"][f]
        if m.sum():
            r[f"{k}_never"] = 100 * np.average(x.told[m] == 0, weights=w[m])
            r[f"{k}_help"] = 100 * np.average(x.sought_help[m] == 1, weights=w[m])
        r[f"{k}_never_published"], r[f"{k}_help_published"] = p[f"{k}_never"][f], p[f"{k}_help"][f]
    rows.append(r)
t = pd.DataFrame(rows)
t.to_csv(C.TAB / "comparison_with_published.csv", index=False)
for a in ("women", "prevalence", "both_n", "both_never", "both_help", "only_n", "only_never", "only_help"):
    g = (t[a] - t[a + "_published"]).abs()
    print(f"{a:12s} largest difference {g.max():9.2f} in {t.file[g.idxmax()]}, average {g.mean():7.2f}")
