"""Step 2. Code the variables in the same way for all 18 surveys.

Output: data/women.parquet, one row per woman interviewed about violence.
Missing answers keep their own category in the predictors and are counted in a log.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import config as C

EVER = (1, 2, 3, 4)        # often, sometimes, not in the last 12 months, yes with timing missing


def col(d, name):
    return d[name] if name in d else pd.Series(np.nan, index=d.index)


def ever(d, name):
    """1 if the act ever happened, 0 if not, missing if not asked or not answered."""
    x = col(d, name)
    return pd.Series(np.where(x.isin(EVER), 1., np.where(x == 0, 0., np.nan)), index=d.index)


def any_of(cols):
    """1 if any is 1, 0 if at least one was answered and none is 1, missing if none was answered."""
    m = pd.concat(cols, axis=1)
    return m.max(axis=1)


def cat(x, bins, labels, missing="missing"):
    out = pd.cut(x, bins=bins, labels=labels).astype(object)
    return out.where(x.notna(), missing)


def mapc(x, m, missing="missing"):
    return x.map(m).astype(object).where(lambda s: s.notna(), missing)


ATTEMPT = ("attempt", "tried", "try to", "persua")
FOUGHT = ("fought", "fight")


def sexual_acts(labels):
    """Split the act items D105H to D105N by variable label into forced sexual acts, physical acts and attempts.

    The letter of an item differs between surveys. Philippines 2008 and 2013 asked about attempts and persuasion
    in items of their own, which count neither as sexual nor as physical violence here."""
    sexual, physical, attempts = [], [], []
    for k in [f"D105{c}" for c in "HIJKLMN"]:
        if k not in labels:
            continue
        lab = (labels[k] or "").lower()
        if any(t in lab for t in ATTEMPT):
            attempts.append(k)
        elif any(t in lab for t in ("sex", "forced", "force ", "intercourse")):
            sexual.append(k)
        else:
            physical.append(k)
    return sexual, physical, attempts


def code_survey(stem, country, iso, years):
    d = pd.read_parquet(C.DATA / "extract" / f"{stem}.parquet")
    info = json.loads((C.DATA / "extract" / f"{stem}_labels.json").read_text())
    o = pd.DataFrame(index=d.index)
    o["file"], o["country"], o["iso"], o["years"] = stem, country, iso, years
    o["psu"] = stem + "_" + d["V021"].astype(int).astype(str)
    s, source = col(d, "V022"), "V022"
    if s.isna().all() or s.nunique() < 2:
        s, source = col(d, "V023"), "V023"
    if s.isna().all() or s.nunique() < 2:
        s, source = d["V024"] * 10 + d["V025"], "V024 and V025"
    o["stratum"] = stem + "_" + s.fillna(-1).astype(int).astype(str)
    o["dweight"] = d["D005"] / 1e6
    o["wweight"] = d["V005"] / 1e6

    # ---- violence
    acts, other_physical, attempts = sexual_acts(info["labels"])
    partner = [ever(d, k) for k in acts] + [ever(d, "D130B")]
    yes = lambda k: pd.Series(np.where(col(d, k) == 1, 1., np.where(col(d, k).isna(), np.nan, 0.)), index=d.index)
    o["sv_partner"] = any_of(partner)
    o["sv_partner_common"] = any_of([ever(d, "D105H"), ever(d, "D105I")]).fillna(0)
    o["sv_other"] = any_of([yes("D124"), yes("D125")])
    o["sv"] = o[["sv_partner", "sv_other"]].max(axis=1)       # missing when a woman answered no question on sexual violence
    o["sv_partner"] = o["sv_partner"].fillna(0)               # women who never had a partner were not asked
    o["d108"] = yes("D108")
    phys = [ever(d, f"D105{c}") for c in "ABCDEFG"] + [ever(d, k) for k in other_physical] + [ever(d, "D130A")]
    o["pv_partner"] = any_of(phys).fillna(0)
    # physical violence by others and in pregnancy: "no one" (Y) equal to 0 means that at least one person did it
    oth = lambda stub: pd.Series(np.where(col(d, stub + "Y") == 0, 1., 0.), index=d.index)
    o["pv_other"] = np.maximum(oth("D115"), oth("D118"))
    o["pv"] = o[["pv_partner", "pv_other"]].max(axis=1)
    o["any_violence"] = o[["sv", "pv"]].max(axis=1)
    o["sv_only"] = ((o["sv"] == 1) & (o["pv"] == 0)).astype(float)

    # ---- telling
    # Philippines 2008 lists "fought back" among the sources of help, and fighting back is neither help nor telling
    fought = [k for k in C.D119 + C.FOUGHT_BACK if k in d and any(t in (info["labels"].get(k) or "").lower() for t in FOUGHT)]
    src = [k for k in C.D119 if k in d and k != "D119Y" and k not in fought]
    named = (d[src] == 1).any(axis=1) if src else pd.Series(False, index=d.index)
    # "sought help from no one" (Y) equal to 0 means that the woman sought help, also when the file gives no source
    unnamed = (col(d, "D119Y") == 0) & ~named & ~(d[fought] == 1).any(axis=1)
    helped = named | unnamed
    asked = d[[k for k in C.D119 if k in d]].notna().any(axis=1)
    told = col(d, "D128") == 1
    not_told = col(d, "D128") == 0
    o["sought_help"] = np.where(helped, 1., np.where(asked, 0., np.nan))
    o["told"] = np.where(helped | told, 1., np.where(not_told, 0., np.nan))
    form = [k for k in C.FORMAL if k in d]
    o["told_formal"] = np.where((d[form] == 1).any(axis=1), 1., np.where(asked, 0., np.nan))

    # ---- predictors
    o["age"] = d["V012"]
    o["p_age"] = mapc(d["V013"], {1: "15-19", 2: "20-24", 3: "25-29", 4: "30-34", 5: "35-39", 6: "40-44", 7: "45-49"})
    sch = d["V106"].where(d["V106"] <= 3)
    o["school_years"] = col(d, "V133").where(col(d, "V133") <= 30)
    o["p_school"] = mapc(sch, {0: "none", 1: "primary", 2: "secondary", 3: "higher"})
    lit = col(d, "V155")
    lit = lit.where(~(lit.isna() & (sch >= 2)), 2)
    o["p_literacy"] = mapc(lit, {0: "cannot read", 1: "reads part", 2: "reads", 3: "other", 4: "other"})
    o["wealth"] = d["V190"].where(d["V190"].between(1, 5))
    o["p_wealth"] = mapc(o["wealth"], {1: "poorest", 2: "poorer", 3: "middle", 4: "richer", 5: "richest"})
    o["p_urban"] = mapc(d["V025"], {1: "urban", 2: "rural"})
    ms = mapc(d["V501"], {0: "never married", 1: "in a union", 2: "in a union", 3: "widowed", 4: "separated", 5: "separated"})
    o["p_marital"] = ms
    union = ms == "in a union"
    o["p_union_age"] = cat(d["V511"], [0, 14, 17, 20, 60], ["under 15", "15-17", "18-20", "21+"], "missing")
    o.loc[ms == "never married", "p_union_age"] = "not married"
    o["p_children"] = cat(d["V201"], [-1, 0, 1, 2, 3, 30], ["0", "1", "2", "3", "4+"])
    o["p_pregnant"] = mapc(col(d, "V213"), {0: "no", 1: "yes"})
    wk, earn = col(d, "V714"), col(d, "V741")
    work = pd.Series("missing", index=d.index, dtype=object)
    work[wk == 0] = "not working"
    work[(wk == 1) & earn.isin([0, 3])] = "works, no cash"
    work[(wk == 1) & earn.isin([1, 2])] = "works for cash"
    o["p_work"] = work
    w12 = col(d, "V731")
    o["cash_12m"] = np.where(w12.isin([1, 2, 3]) & earn.isin([1, 2]), 1., np.where((w12 == 0) | earn.isin([0, 3]), 0., np.nan))
    say = pd.concat([pd.Series(np.where(col(d, k).isin([1, 2, 3]), 1., np.where(col(d, k).isin([4, 5, 6]), 0., np.nan)),
                               index=d.index) for k in ("V743A", "V743B", "V743D")], axis=1)
    n_say = say.sum(axis=1, min_count=3)
    o["p_say"] = mapc(n_say, {0: "none", 1: "one", 2: "two", 3: "three"})
    o.loc[~union, "p_say"] = "not in a union"
    beat = pd.concat([(col(d, f"V744{c}") == 1).astype(float).where(col(d, f"V744{c}").notna()) for c in "ABCDE"], axis=1)
    o["p_beating"] = cat(beat.sum(axis=1, min_count=1), [-1, 0, 2, 5], ["0", "1-2", "3-5"])
    for k, n in (("V157", "newspaper"), ("V158", "radio"), ("V159", "tv")):
        o[f"p_{n}"] = mapc(col(d, k), {0: "no", 1: "no", 2: "weekly", 3: "weekly"})
    for k, n in (("V467B", "permission"), ("V467C", "money"), ("V467D", "distance"), ("V467F", "alone")):
        o[f"p_care_{n}"] = mapc(col(d, k), {0: "no", 2: "no", 1: "big problem"})
    gap = col(d, "V730").where(col(d, "V730") < 97) - d["V012"]
    o["p_partner_age"] = cat(gap, [-60, 0, 4, 9, 90], ["same age or younger", "1-4 older", "5-9 older", "10+ older"])
    o.loc[~union, "p_partner_age"] = "not in a union"
    o["p_partner_school"] = mapc(col(d, "V701"), {0: "none", 1: "primary", 2: "secondary", 3: "higher"})
    o.loc[ms == "never married", "p_partner_school"] = "not married"
    pw = col(d, "V705")
    o["p_partner_work"] = np.where(pw == 0, "not working", np.where(pw.between(1, 96), "working", "missing"))
    o.loc[ms == "never married", "p_partner_work"] = "not married"

    # ---- second set of predictors
    never = ms == "never married"
    drink = pd.Series("missing", index=d.index, dtype=object)
    drink[col(d, "D113") == 0] = "does not drink"
    drink[col(d, "D113") == 1] = "drinks"
    drink[(col(d, "D113") == 1) & (col(d, "D114") == 1)] = "often drunk"
    o["q_drink"] = drink.where(~never, "not married")
    ctl = pd.concat([(col(d, f"D101{c}") == 1).astype(float).where(col(d, f"D101{c}").notna()) for c in "ABCDE"], axis=1)
    o["q_control"] = cat(ctl.sum(axis=1, min_count=3), [-1, 0, 2, 5], ["0", "1-2", "3-5"]).where(~never, "not married")
    o["q_father"] = mapc(col(d, "D121"), {0: "no", 1: "yes"})

    # ---- groups for the hypotheses
    o["union"] = union.astype(float)
    o["widowed"], o["never"] = (ms == "widowed").astype(float), never.astype(float)
    o["nocash"] = 1 - o["cash_12m"]
    o["nosay"] = np.where(~union, 0., np.where(o["p_say"] == "missing", np.nan, (o["p_say"] == "none").astype(float)))
    # ---- used only for the comparison with the DHS tables, which count forced first intercourse and fighting back
    o["first_forced"] = (col(d, "D123") == 2).astype(float)
    o["help_or_fought"] = np.where(helped | (d[fought] == 1).any(axis=1), 1., 0.)
    o["source_unknown"] = unnamed.astype(float)
    log = [dict(file=stem, variable=k, label=info["labels"][k], used_as=use)
           for ks, use in ((acts, "forced sexual act"), (other_physical, "physical act"), (attempts, "attempt, not counted"),
                           (src, "source of help"), (fought, "fought back, not counted")) for k in ks if k in info["labels"]]
    return o, log, source


def compare_sampling(sources):
    """Women, primary sampling units and strata of ALL women in each file beside the numbers in the national report (report_sampling.csv)."""
    r = pd.read_csv(Path(__file__).with_name("report_sampling.csv")).set_index("file")
    rows = []
    for stem, source in sources.items():
        info = json.loads((C.DATA / "extract" / f"{stem}_labels.json").read_text())
        s = info.get("sampling")
        if s is None:
            continue
        row = dict(file=stem, women_file=info["all_women"], women_report=r.women[stem], units_file=s["V021"], units_report=r.units[stem],
                   strata_V022=s["V022"], strata_V023=s["V023"], strata_region_residence=s["V024 and V025"],
                   source=source, strata_file=s[source], strata_report=r.strata[stem])
        for k in ("women", "units", "strata"):
            a, b = row[f"{k}_file"], row[f"{k}_report"]
            row[f"{k}_check"] = "not in the report" if pd.isna(b) else "same" if a == b else "different"
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    done = [code_survey(s, c, i, y) for s, _, c, i, y in C.SURVEYS if (C.DATA / "extract" / f"{s}.parquet").exists()]
    w = pd.concat([o for o, *_ in done], ignore_index=True)
    C.TAB.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([r for _, log, _ in done for r in log]).to_csv(C.TAB / "log_variable_labels.csv", index=False)
    units = w.groupby(["file", "stratum"]).psu.nunique()
    pd.DataFrame([dict(file=o.file.iloc[0], source=s, strata=len(units[o.file.iloc[0]]), units=int(units[o.file.iloc[0]].sum()),
                       strata_with_one_unit=int((units[o.file.iloc[0]] == 1).sum())) for o, _, s in done]).to_csv(C.TAB / "log_strata.csv", index=False)
    x = compare_sampling({o.file.iloc[0]: s for o, _, s in done})
    if len(x):
        x.to_csv(C.TAB / "log_sampling.csv", index=False)
        print("Numbers that differ from the national report:")
        for k in ("women", "units", "strata"):
            for q in x[x[f"{k}_check"] == "different"].itertuples():
                print(f"  {q.file}: {k} {getattr(q, k + '_file')} in the file, {getattr(q, k + '_report'):.0f} in the report")
    steps = w.groupby(["country", "file"]).agg(
        interviewed=("sv", "size"), sexual_violence=("sv", "sum"), sexual_only=("sv_only", "sum"),
        violence_missing=("sv", lambda x: int(x.isna().sum())),
        telling_missing=("told", lambda x: int((x.isna() & (w.loc[x.index, "sv"] == 1)).sum())),
        help_source_unknown=("source_unknown", lambda x: int(((x == 1) & (w.loc[x.index, "sv"] == 1)).sum())),
        zero_weight=("dweight", lambda x: int((~(x > 0)).sum()))).reset_index()
    keep = (w["dweight"] > 0) & w["sv"].notna() & ~((w["sv"] == 1) & w["told"].isna())
    steps["analysed"] = w[keep].groupby(["country", "file"]).size().values
    steps.to_csv(C.TAB / "log_sample_steps.csv", index=False)
    preds = [c for c in w if c[:2] in ("p_", "q_")]
    miss = w.groupby("file")[preds].agg(lambda x: 100 * (x == "missing").mean()).T
    miss.to_csv(C.TAB / "log_missing_answers.csv")
    w.loc[w["dweight"] > 0, ["file", "dweight", "sv", "pv", "told", "first_forced", "help_or_fought"]].to_parquet(C.DATA / "comparison.parquet")
    w[keep].drop(columns=["first_forced", "help_or_fought", "source_unknown"]).reset_index(drop=True).to_parquet(C.DATA / "women.parquet")
    print(steps.to_string(index=False)); print("women analysed:", int(keep.sum()))
