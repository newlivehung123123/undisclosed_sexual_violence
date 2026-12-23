"""Table 2 must equal the average of the nine country means, computed here from the survey weights of each woman."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import engine as E, numpy as np, pandas as pd, step7_tables as T

d = E.women()
kept = {}
T.save = lambda name, table, *text: kept.update({name: table})
T.characteristics(E.Study(d))
table = kept["table_2"].set_index("Characteristic")

d = d.assign(w=d.dweight / d.groupby("file").dweight.transform("sum"))          # every survey the same total
v = d[d.sv == 1]
wrong = 0
for name, x in {"Age in years, mean": v.age, "Years of schooling, mean": v.school_years,
                "Never married, %": 100.0 * (v.p_marital == "never married").where(v.p_marital.notna()),
                "Physical violence as well, %": 100.0 * (1 - v.sv_only)}.items():
    for told, column in ((1, "Told someone"), (0, "Never told anyone")):
        s = v.assign(x=pd.to_numeric(x))[(v.told == told) & x.notna()]
        value = np.mean([np.average(g.x, weights=g.w) for _, g in s.groupby("country")])
        shown = float(table.loc[name, column].replace("−", "-"))
        ok = abs(shown - value) <= 0.0501
        wrong += not ok
        print("PASS" if ok else "FAIL", name, column, shown, round(value, 3))
sys.exit(wrong > 0)
