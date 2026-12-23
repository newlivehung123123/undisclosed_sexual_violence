"""Estimates for all hypotheses. Usage: python3 step4_main.py PART [B]

estimates   the four models, 100 random draws, all statistics, the placebo test, scores and coefficients
bootstrap   B bootstrap samples with refitted models, then standard errors, p-values and the Holm correction
curve       the correction with 5% to 100% of the women surveyed
gain        the gain of the correction when telling is assigned at random, which contains no label bias (after estimates)
"""
import json, sys
import numpy as np, pandas as pd
from joblib import Parallel, delayed
import config as C, enet, engine as E, inference as I

CURVE = (0.05, 0.10, 0.20, 0.30, 0.40, 0.60, 0.80, 1.00)


def found(st, r, w):
    """Share of never-told and of told women found when 1% to 100% of the women in a country are flagged."""
    out = {}
    for lab, m in (("never told", st.hid), ("told", st.T)):
        i = np.where(m)[0]
        out[lab] = [np.nanmean(st.mean((r >= 100 - t) * 100.0, i, w)) for t in range(1, 101)]
    return out


def estimates():
    st = E.Study(E.women(), **E.tuning())
    R = st.run(shares=C.SHARES, versions=("approved", "survey"))
    s = pd.Series(st.statistics(R, st.w), name="estimate").rename_axis("statistic")
    s.to_csv(C.TAB / "estimates.csv")
    p = st.placebo(R, st.w)
    p.to_csv(C.TAB / "placebo_draws.csv", index=False)
    rows = []
    for name, r in {"all": [R["all"]], "disclosed": [R["disclosed"]], "random": R["random"][:10],
                    "corrected": R["corrected approved 40"]}.items():
        f = [found(st, x, st.w) for x in r]
        for g in ("never told", "told"):
            rows += [dict(model=name, group=g, flagged=t + 1, found=v) for t, v in enumerate(np.mean([x[g] for x in f], axis=0))]
    pd.DataFrame(rows).to_csv(C.TAB / "flagged_curves.csv", index=False)
    # predicted probabilities for the tables on calibration, and coefficients of models fitted on all women
    o = st.d[["file", "country", "psu"]].assign(weight=st.w, sv=st.V, told=st.T, rank_random=np.mean(R["random"], axis=0),
                                                rank_all=R["all"], rank_disclosed=R["disclosed"], rank_corrected=np.mean(R["corrected approved 40"], axis=0))
    use, coef = np.ones(len(st.V), bool), {}
    for name, y, key in (("all", st.V, "all"), ("disclosed", st.T, "disclosed"), ("random", st.draw(0), ("random", 0))):
        o[f"p_{name}"] = 1 / (1 + np.exp(-st.scores(key, y.astype(float), st.w)))
        b0, b, _ = enet.fit(st.Z, y, st.w, use, st.k, st.lam, st.a)
        coef[name] = np.append(b, b0)
    b0, b, _ = enet.fit(st.ZV, st.T[st.iv].astype(float), st.w[st.iv], np.ones(len(st.iv), bool), st.k, st.lam_e, st.a_e)
    coef["telling"] = np.append(b, b0)
    pd.DataFrame(coef, index=st.names + ["intercept"]).rename_axis("term").to_csv(C.TAB / "coefficients.csv")
    o.to_parquet(C.DATA / "scores.parquet")


def curve():
    st = E.Study(E.women(), **E.tuning())
    st.run(draws=[], splits=[])                            # starting values
    d, st.d = st.d, None
    base = st.ranks(st.scores("disclosed", st.T.astype(float), st.w), st.w)

    def one(share, split):
        r = st.ranks(st.corrected(split, share, st.w), st.w)
        x = st.statistics({"disclosed": base, "corrected": r}, st.w)
        return dict(share=share, split=split, gain=x["H4, corrected"], rank=x["rank never told, corrected"], disclosed=x["rank never told, disclosed"],
                    flagged10=x["flagged 10, never told, corrected"], flagged20=x["flagged 20, never told, corrected"])
    jobs = [(a, b) for a in CURVE for b in range(C.SPLITS if a < 1 else 1)]
    pd.DataFrame(Parallel(n_jobs=I.JOBS)(delayed(one)(*j) for j in jobs)).to_csv(C.TAB / "learning_curve.csv", index=False)
    x = st.statistics({"all": st.ranks(st.scores("all", st.V.astype(float), st.w), st.w)}, st.w)
    (C.TAB / "learning_curve_all.json").write_text(json.dumps({"all": x["rank never told, all"]}))


def gain(draws=C.DRAWS, models=(("approved", 0.40), ("approved", 0.20), ("approved", 0.10), ("weights", 0.40), ("answers", 0.40),
                                ("survey", 0.40), ("survey", 0.20), ("survey", 0.10))):
    """Assign telling at random within survey and fold, then repeat the correction.

    The corrected model also learns from survey answers and from weights, so its rank can increase without any
    difference between women who tell and women who do not. The average gain over the random draws measures that part.
    The average gain and the gain above random telling are added to estimates.csv.
    """
    st = E.Study(E.women(), **E.tuning())
    st.run(draws=[], splits=[])                            # starting values
    d, st.d = st.d, None

    def one(r):
        y = st.draw(r)                                     # the women who are treated as having told someone
        base = st.ranks(st.scores(("random", r), y.astype(float), st.w), st.w)
        hid, out = np.where(st.V & ~y)[0], {"draw": r}
        for v, share in models:
            m = st.mean(st.ranks(st.corrected(r, share, st.w, v, r=r), st.w) - base, hid, st.w)
            name = f"corrected {v} {int(round(share * 100))}"
            out[name] = np.nanmean(m)
            out |= {f"{name}|{c}": x for c, x in zip(st.countries, m)}
        return out
    g = pd.DataFrame(Parallel(n_jobs=I.JOBS)(delayed(one)(r) for r in range(draws))).set_index("draw")
    g.to_csv(C.TAB / "placebo_gain.csv")
    f = C.TAB / "estimates.csv"
    e = pd.read_csv(f, index_col=0)["estimate"]
    for name, x in g.mean().items():
        e[f"gain random telling, {name}"] = x
        if f"H4, {name}" in e:
            e[f"H4 above random telling, {name}"] = e[f"H4, {name}"] - x
    e.to_csv(f)


def boot(B):
    st = E.Study(E.women(), **E.tuning())
    base, reps = I.bootstrap(st, "main", B, draws=range(10), splits=range(5), versions=("approved", "survey"), null=range(5))
    est = pd.read_csv(C.TAB / "estimates.csv", index_col=0)["estimate"]
    t = I.summary(est, base, reps)
    t.to_csv(C.TAB / "results_main.csv")
    h = I.hypothesis_table(t)
    p = pd.read_csv(C.TAB / "placebo_draws.csv")
    if (C.TAB / "placebo_gain.csv").exists():
        x = pd.read_csv(C.TAB / "placebo_gain.csv")["corrected approved 40"]
        p["H4 above random telling, corrected approved 40"] = x - x.mean()      # H4 is the gain minus the average gain when telling is random
    for n, (stat, _) in I.HYPOTHESES.items():               # share of random draws at least as extreme
        if stat in p:
            h.loc[stat, "p_placebo"] = (1 + ((p[stat] - p[stat].mean()).abs() >= abs(est[stat] - p[stat].mean())).sum()) / (len(p) + 1)
    h.to_csv(C.TAB / "hypotheses.csv")
    print(h.round(4).to_string())


if __name__ == "__main__":
    part = sys.argv[1]
    if part == "estimates":
        estimates()
    elif part == "curve":
        curve()
    elif part == "gain":
        gain(int(sys.argv[2]) if len(sys.argv) > 2 else C.DRAWS)
    else:
        boot(int(sys.argv[2]) if len(sys.argv) > 2 else C.BOOT)
