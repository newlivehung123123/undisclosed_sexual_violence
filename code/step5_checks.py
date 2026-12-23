"""Sensitivity checks. Usage: python3 step5_checks.py [B] [NAME ...]

Every check repeats the four models and the bootstrap with one part of the design changed.
"""
import sys
import numpy as np, pandas as pd
from pathlib import Path
import config as C, engine as E, inference as I


def population_weights(d):
    """Women count in proportion to the female population aged 15 to 49 of the country (population.csv)."""
    pop = pd.read_csv(Path(__file__).with_name("population.csv")).set_index("country")["women_15_49"]
    share = d.dweight / d.groupby("file")["dweight"].transform("sum")
    return share * d.country.map(pop) / d.groupby("country")["file"].transform("nunique")


def checks():
    d = E.women()
    t = E.tuning()
    ever = d[(d.p_marital != "never married") & d.sv_partner.notna()]
    other_only = (ever.sv == 1) & (ever.sv_partner == 0)
    common = ever[ever.sv_partner_common.notna()]
    ind = d.country == "India"
    return {
        # name: (women, options of the class Study, options of the models)
        "sexual_violence_only": (d[~((d.sv == 1) & (d.sv_only == 0))], {}, {}),
        "partner_violence": (ever[~other_only], dict(violence="sv_partner"), {}),
        "partner_violence_common_questions": (common[~((common.sv == 1) & (common.sv_partner_common == 0))], dict(violence="sv_partner_common"), {}),
        "formal_sources": (d, dict(telling="told_formal"), {}),
        "formal_sources_india": (d[ind], dict(telling="told_formal"), {}),
        "latest_survey": (d[d.file.isin(list(C.LATEST.values()))], {}, {}),
        "india_alone": (d[ind], {}, {}),
        "without_india": (d[~ind], {}, {}),
        "population_weights": (d.assign(popweight=population_weights(d)), dict(weights="population"), {}),
        "never_told_excluded_from_training": (d, dict(drop_hidden=True), {}),
        "second_predictor_set": (d, dict(preds=E.FIRST + E.SECOND), {}),
        "eight_countries_to_ninth": (d, dict(by_country_folds=True), {}),
        "other_shares_surveyed": (d, {}, dict(shares=(0.10, 0.20), versions=("approved", "survey"), splits=range(5), draws=[], null=range(20))),
        "other_corrections": (d, {}, dict(versions=("weights", "answers", "unbiased", "constant"), draws=[], null=range(20))),
        "weaker_penalty": (d, dict(lam=t["lam"] / 10, lam_e=t["lam_e"] / 10), {}),
        "stronger_penalty": (d, dict(lam=t["lam"] * 10, lam_e=t["lam_e"] * 10), {}),
        "cases_within_type_of_violence": (d, dict(within="sv_only"), {}),
        "no_marital_status": (d, dict(preds=E.NO_MARITAL), {}),
    }, t


def run(name, B):
    every, tune = checks()
    d, study, models = every[name]
    st = E.Study(d, **{**tune, **study})
    full = {**dict(draws=range(40), splits=range(C.SPLITS), null=range(20)), **models}
    est = pd.Series(st.statistics(st.run(**full), st.w))
    base, reps = I.bootstrap(st, name, B, **{**dict(draws=range(5)), **models, "splits": range(3), "null": range(3)})
    t = I.summary(est, base, reps)
    t.insert(0, "check", name)
    t["women"], t["cases"], t["told"] = len(d), int(st.V.sum()), int(st.T.sum())
    t.to_csv(C.TAB / f"check_{name}.csv")
    keep = [v[0] for v in I.HYPOTHESES.values() if v[0] in t.index] + [n for n in t.index if n.startswith("H4") and "|" not in n]
    print(name, t.loc[list(dict.fromkeys(keep)), ["estimate", "se"]].round(2).T.to_string(), flush=True)


if __name__ == "__main__":
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    for n in sys.argv[2:] or list(checks()[0]):
        run(n, B)
