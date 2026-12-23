"""A saved bootstrap piece must be used again only for the same code, settings and data."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import engine as E, inference as I

d = E.women()
d = d[d.country.isin(["Cambodia", "Myanmar"])]
kw = dict(draws=range(5), splits=range(3))
first = I.mark(E.Study(d), kw)
d2 = d.copy()
i = d2.index[d2.told == 1][0]
d2.loc[i, "told"] = 0
tests = {"same code, settings and data": I.mark(E.Study(d), kw) == first,
         "one answer on telling changed": I.mark(E.Study(d2), kw) != first,
         "another penalty": I.mark(E.Study(d, lam=2e-3), kw) != first,
         "another number of random draws": I.mark(E.Study(d), dict(draws=range(6), splits=range(3))) != first,
         "another definition of telling": I.mark(E.Study(d, telling="told_formal"), kw) != first,
         "another predictor set": I.mark(E.Study(d, preds=E.FIRST + E.SECOND), kw) != first,
         "random cases within type of violence": I.mark(E.Study(d, within="sv_only"), kw) != first}
for k, ok in tests.items():
    print("PASS" if ok else "FAIL", k)
sys.exit(not all(tests.values()))
