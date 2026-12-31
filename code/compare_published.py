"""Compare the coded data with the tables of the DHS Program for the same surveys.

The DHS tables count forced first intercourse as sexual violence and fighting back as seeking help in the three surveys that asked
these questions, and keep women without an answer on telling in the denominator. The columns with the ending _dhs follow the
definitions of the DHS tables, the columns with the ending _study follow the definitions of the paper, and the columns with the
ending _published hold the DHS numbers."""
import numpy as np, pandas as pd
import config as C
from pathlib import Path

d = pd.read_parquet(C.DATA / "comparison.parquet")
p = pd.read_csv(Path(__file__).with_name("published.csv")).set_index("file")
rows = []
for f, x in d.groupby("file"):
    w = x.dweight
    r = dict(file=f, women=len(x), women_published=p.women[f])
    # the DHS table of Nepal 2011 on sexual violence only excludes women whose only answer concerned forced first intercourse
    first = (x.first_forced == 1) & ~((f == "NPIR61") & (x.pv == 0))
    for end, v in (("study", x.sv == 1), ("dhs", (x.sv == 1) | (x.first_forced == 1))):
        v = v & ~x.told.isna() if end == "study" else v
        r[f"prevalence_{end}"] = 100 * np.average(v, weights=w)
        for k, m in (("both", v & (x.pv == 1)), ("only", v & (x.pv == 0) & ((x.sv == 1) | first))):
            r[f"{k}_n_{end}"] = int(m.sum())
            if m.sum():
                r[f"{k}_never_{end}"] = 100 * np.average(x.told[m] == 0, weights=w[m])
                r[f"{k}_help_{end}"] = 100 * np.average(x.help_or_fought[m] == 1, weights=w[m])
    r.update({f"{a}_published": p[a][f] for a in ("prevalence", "both_n", "both_never", "both_help", "only_n", "only_never", "only_help")})
    rows.append(r)
t = pd.DataFrame(rows)
t.to_csv(C.TAB / "comparison_with_published.csv", index=False)
for a in ("women", "prevalence", "both_n", "both_never", "both_help", "only_n", "only_never", "only_help"):
    g = (t[a if a == "women" else a + "_dhs"] - t[a + "_published"]).abs()
    print(f"{a:12s} largest difference {g.max():9.2f} in {t.file[g.idxmax()]}, average {g.mean():7.2f}")
