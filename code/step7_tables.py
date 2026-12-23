"""Write every table as it will appear in the paper and in the Supplementary Materials.

Each table is a CSV file in output/tables/final with display text. index.json holds titles and notes.
"""
import json
import numpy as np, pandas as pd
import config as C, engine as E, supplement as S
from supplement import num, pv

OUT = C.TAB / "final"
INDEX = {}
LAB = {"union": "In a union (reference: separated or divorced)", "widowed": "Widowed", "never": "Never married",
       "nocash": "No paid work for cash", "nosay": "In a union, no say in household decisions",
       "schooling": "Years of schooling", "wealth": "Wealth quintile"}


def ci(r, k=2):
    return f"[{num(r.low, k)}, {num(r.high, k)}]"


def save(name, table, title, note):
    table.to_csv(OUT / f"{name}.csv", index=False)
    INDEX[name] = dict(title=title, note=note)


def wmean(x, w):
    m = x.notna()
    return np.average(x[m], weights=w[m]) if m.any() else np.nan


def gap(x, w, told, d):
    """Means of women who told someone and of women who never told anyone, and the standard error of the difference.
    Each mean is the average of the country means. Women of the two groups live in the same sampling units, so the two
    means are not independent and one sum over sampling units holds both."""
    e, means = pd.Series(0.0, index=x.index), {}
    for group, sign in ((0, 1), (1, -1)):
        m = (told == group) & x.notna()
        y, u, c = x[m].astype(float), w[m], d.country[m]
        total = u.groupby(c).transform("sum")
        centre = (u * y).groupby(c).transform("sum") / total
        k = c.nunique()
        means[group] = centre.groupby(c).first().mean()
        e[m] = sign * u * (y - centre) / total / k
    u = e.groupby([d.file, d.stratum, d.psu]).sum()
    g = u.groupby(level=[0, 1])
    n = g.transform("size")
    return means[1], means[0], np.sqrt(((u - g.transform("mean")) ** 2 * n / (n - 1).clip(lower=1)).sum())


def surveys(d):
    rows = []
    for stem, _, country, _, years in C.SURVEYS:
        x = d[d.file == stem]
        v = x[x.sv == 1]
        rows.append({"Country": country, "Survey": years, "Women": f"{len(x):,}", "Women who experienced sexual violence": f"{len(v):,}",
                     "Weighted %": num(100 * wmean(x.sv, x.dweight), 1), "Told someone": f"{int(v.told.sum()):,}",
                     "Never told anyone": f"{int((v.told == 0).sum()):,}", "Never told anyone, weighted %": num(100 * wmean(1 - v.told, v.dweight), 1),
                     "Told a formal source, weighted %": num(100 * wmean(v.told_formal, v.dweight), 1)})
    v = d[d.sv == 1]
    rows.append({"Country": "All", "Survey": "18 surveys", "Women": f"{len(d):,}", "Women who experienced sexual violence": f"{len(v):,}", "Weighted %": "",
                 "Told someone": f"{int(v.told.sum()):,}", "Never told anyone": f"{int((v.told == 0).sum()):,}",
                 "Never told anyone, weighted %": "", "Told a formal source, weighted %": ""})
    save("table_1", pd.DataFrame(rows), "Surveys and women in the sample",
         "Percentages use the survey weight for the domestic violence questions. Formal sources are the police, lawyers, doctors and social services.")


def characteristics(st):
    d = st.d                                               # the class Study sorts the women, and st.w has the same order
    v = d[d.sv == 1].copy()
    v["w"] = pd.Series(st.w, index=d.index)[v.index]
    rows = []
    def line(lab, x, k=1, scale=100):
        m1, m0, se = (z * scale for z in gap(x, v.w, v.told, v))
        rows.append({"Characteristic": lab, "Told someone": num(m1, k), "Never told anyone": num(m0, k), "Difference": num(m0 - m1, k), "SE": num(se, k)})
    line("Age in years, mean", v.age, 1, 1)
    line("Years of schooling, mean", v.school_years, 1, 1)
    for lab, c, val in (("In a union, %", "p_marital", "in a union"), ("Separated or divorced, %", "p_marital", "separated"), ("Widowed, %", "p_marital", "widowed"),
                        ("Never married, %", "p_marital", "never married"), ("Urban, %", "p_urban", "urban")):
        line(lab, (v[c] == val).astype(float).where(v[c].notna()))
    line("Paid work for cash in the past 12 months, %", v.cash_12m.astype(float))
    line("In a union, no say in household decisions, %", v.nosay.where(v.union == 1).astype(float))
    for q in range(1, 6):
        line(f"Wealth quintile {q}, %", (v.wealth == q).astype(float).where(v.wealth.notna()))
    line("Physical violence as well, %", (1 - v.sv_only).astype(float))
    line("Sexual violence by a husband or partner, %", v.sv_partner.astype(float))
    save("table_2", pd.DataFrame(rows), "Characteristics of women who told someone about violence and women who never told anyone",
         "The sample is women who experienced sexual violence. Each value is the average of the values in the nine countries. Difference is the value for women who never told anyone minus the value for women who told someone. SE is the standard error clustered by sampling unit within strata.")


def regression_women(st):
    """Number of women in the regression of the change in risk rank, and number without one of the seven characteristics."""
    a, b = np.isin(st.reg_i, np.where(st.hid)[0]).sum(), st.hid.sum()
    c, e = np.isin(st.reg_i, np.where(st.T)[0]).sum(), st.T.sum()
    return dict(never=int(a), never_missing=int(b - a), told=int(c), told_missing=int(e - c))


def tests(t, h):
    rows = []
    for c in [None] + C.COUNTRIES:
        k = "" if c is None else f"|{c}"
        r = {"Country": c or "All nine countries"}
        for lab, s in (("Risk rank, random cases", "rank never told, random"), ("Risk rank, disclosed cases", "rank never told, disclosed")):
            r[lab] = num(t.estimate[s + k], 1)
        for lab, s in (("Change, never told (H1)", "H1"), ("Change, told", "change told"), ("Difference (H2)", "H2")):
            r[lab], r[lab + ", 95% CI"] = num(t.estimate[s + k]), ci(t.loc[s + k])
        r["p, H1"], r["p, H2"] = pv(t.p["H1" + k]), pv(t.p["H2" + k])
        rows.append(r)
    save("table_3", pd.DataFrame(rows), "Change in risk rank when the model learns from disclosed cases",
         "Risk rank runs from 0 to 100 within a country. Change is the rank in the disclosed-cases model minus the rank in the random-cases model. "
         f"Holm-adjusted p-values for all nine countries are {pv(h.p_holm['H1'])} for H1 and {pv(h.p_holm['H2'])} for H2. Country p-values are not adjusted.")
    rows = []
    for n in E.TERMS:
        r = {"Characteristic": LAB[n]}
        for lab, s in (("Never told anyone", f"H3 {n}"), ("Told someone", f"H3 told, {n}"), ("Never told anyone, one characteristic at a time", f"H3 alone, {n}")):
            r[lab], r[lab + ", SE"], r[lab + ", p"] = num(t.estimate[s]), num(t.se[s]), pv(t.p[s])
        r["Holm-adjusted p"] = pv(h.p_holm[f"H3 {n}"]) if f"H3 {n}" in h.index else ""
        rows.append(r)
    save("table_4", pd.DataFrame(rows), "Characteristics of women linked to the change in risk rank",
         "Coefficients from weighted least squares with an indicator for every survey. The outcome is the rank in the disclosed-cases model minus the rank in the random-cases model. SE is the bootstrap standard error. "
         f"The regressions include {W['never']:,} women who never told anyone and {W['told']:,} women who told someone. "
         f"Women without an answer on one of the seven characteristics are excluded ({W['never_missing']:,} women who never told anyone and {W['told_missing']:,} women who told someone).")
    rows = []
    for lab, s in [("Disclosed cases", "disclosed")] + [(f"Corrected, {int(100 * x)}% of women surveyed", f"corrected approved {int(100 * x)}") for x in C.SHARES] + [("Women surveyed only, 40%, no disclosed cases", "corrected survey 40"), ("Random cases", "random"), ("All cases", "all")]:
        r = {"Model": lab, "Risk rank, never told": num(I_est[f"rank never told, {s}"], 1)}
        g = f"H4, {s}"
        r["Gain over disclosed cases"] = num(I_est[g]) if g in I_est else ""
        r["SE, gain"], r["95% CI, gain"] = (num(t.se[g]), ci(t.loc[g])) if g in t.index else ("", "")
        r["Gain when telling is random"] = num(I_est.get(f"gain random telling, {s}"))
        g = f"H4 above random telling, {s}"
        r["Gain above random telling (H4)"] = num(I_est.get(g))
        r["SE, H4"], r["p, H4"] = (num(t.se[g]), pv(t.p[g])) if g in t.index else ("", "")
        for q in (10, 20):
            r[f"Found when {q}% are flagged, %"] = num(I_est[f"flagged {q}, never told, {s}"], 1)
        rows.append(r)
    extra = (" The gain when telling is random is the average gain over 100 random selections of the women who told someone. "
             "The gain when telling is random can differ from zero, because the corrected model also learns from the survey answers of additional women. "
             "H4 is the gain minus the gain when telling is random. The correction helps women who never told anyone only if H4 is supported and the gain is also above zero. "
             "The model of women surveyed only learns from the answers of the 40% of women who were surveyed and from no disclosed case of any other woman.")
    save("table_5", pd.DataFrame(rows), "Risk rank of women who never told anyone, by model",
         "Gain is the average risk rank in the corrected model minus the average risk rank in the disclosed-cases model. SE is the bootstrap standard error. "
         f"The Holm-adjusted p-value for H4 with 40% of women surveyed is {pv(h.p_holm['H4 above random telling, corrected approved 40'])}.{extra}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    d = E.women().reset_index(drop=True)
    st = E.Study(d, **E.tuning())
    I_est = pd.read_csv(C.TAB / "estimates.csv", index_col=0)["estimate"]
    t, h = pd.read_csv(C.TAB / "results_main.csv", index_col=0), pd.read_csv(C.TAB / "hypotheses.csv", index_col=0)
    t = S.shares(t, I_est)
    W = regression_women(st)
    surveys(d); characteristics(st); tests(t, h); S.write(save, t, h, I_est, wmean, W)
    (OUT / "index.json").write_text(json.dumps(INDEX, indent=1, ensure_ascii=False))
    print(len(INDEX), "tables written")
