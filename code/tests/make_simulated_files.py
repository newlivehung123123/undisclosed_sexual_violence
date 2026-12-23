"""Write simulated DHS files in SPSS format to test the whole pipeline before any real data are opened.

Sample sizes, prevalence and shares of women who never told anyone follow the DHS tables (published.csv).
The share who told someone is set separately for women with sexual violence only and for women with both sexual and
physical violence. Differences in violence and in telling by marital status, paid work, schooling and wealth are the
log odds differences between the percentages in the DHS tables of every survey (published_differences.csv). The
coefficients are calibrated in every survey, because marital status, work, schooling and wealth are correlated in the
simulation and a table compares groups of women without adjustment. The DHS tables do not show telling by say in
household decisions, and the simulated difference is zero. Telling also differs at random between sampling units.
The women are random numbers. Usage: python3 make_simulated_files.py FOLDER SCALE SCENARIO
SCENARIO is "published" (differences in telling as in the DHS tables), "half" (half as large) or "null" (none).
"""
import sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd, pyreadstat
from joblib import Parallel, delayed
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import config as C

P = pd.read_csv(HERE / "published.csv").set_index("file")
SHARES = pd.read_csv(HERE / "published_shares.csv").set_index("file")        # percent of women, DHS API
DIFF = pd.read_csv(HERE / "published_differences.csv").set_index("file").fillna(0).clip(-2, 2)
SIZE = {"published": 1.0, "half": 0.5, "null": 0.0}                         # size of the differences in telling
sg = lambda z: 1 / (1 + np.exp(-z))


def shift(lin, target):
    lo, hi = -15., 15.
    for _ in range(50):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if sg(lin + m).mean() < target else (lo, m)
    return m


def gaps(p, g):
    """Log odds differences between the shares p of groups of women, calculated like published_differences.csv."""
    lo = lambda m: np.log(p[m].mean() / (1 - p[m].mean())) if m.any() else np.nan
    ref, out = lo(g["union"]), {}
    for k in ("separated", "widowed", "never"):
        out[k] = lo(g[k]) - ref
    out["cash"] = lo(g["cash"]) - lo(g["idle"])
    for k, levels in (("school", range(4)), ("wealth", range(1, 6))):
        y = np.array([lo(g[k] == i) for i in levels]); ok = ~np.isnan(y)
        out[k] = np.polyfit(np.arange(len(y))[ok], y[ok], 1)[0] if ok.sum() > 1 else np.nan
    return pd.Series(out)


def calibrate(g, target, groups, fixed=0., rounds=8):
    """Linear predictor whose expected differences between groups of women equal the target.

    groups is a list of (women, share) pairs, and the expected share of every group of women is held at its value."""
    X = pd.DataFrame({k: np.asarray(g[k], float) for k in target.index})
    coef = target.copy()
    for i in range(rounds + 1):
        lin = X.to_numpy() @ coef.to_numpy() + fixed
        p = np.zeros(len(X))
        for m, s in groups:
            p[m] = sg(lin[m] + shift(lin[m], s))
        if i < rounds:
            coef = (coef + (target - gaps(p, g)).fillna(0)).clip(-4, 4)
    return X.to_numpy() @ coef.to_numpy()


def survey(j, stem, country, root=None, scale=1.0, scen="published", rep=0):
    """Simulate one survey. With a folder the survey is saved as an SPSS file, without a folder the table is returned."""
    rng = np.random.default_rng([99, j, rep] if rep else [99, j])
    p, df = P.loc[stem], DIFF.loc[stem]
    n = int(p.women * (scale if p.women > 20000 else max(scale, 0.999)))
    sv_n = p.both_n + p.only_n
    prev, only = sv_n / p.women, p.only_n / sv_n
    told_no_one = np.array([p.both_never, p.only_never if p.only_n else p.both_never]) / 100      # both types, sexual only
    helped = np.array([p.both_help, p.only_help if p.only_n else p.both_help]) / 100
    psu = rng.integers(0, max(n // 25, 20), n)
    st = psu % max((psu.max() + 1) // 15, 5)
    u, u2 = rng.normal(0, .3, (2, psu.max() + 1))[:, psu]
    z = rng.normal(size=n)                                     # social position
    age = rng.integers(15, 50, n)
    sh = SHARES.loc[stem] / 100
    evm = np.clip(1 - sh.never_married, .01, .99)          # ever married, more often at older ages
    marr = rng.random(n) < sg((age - 21) / 2.5 + shift((age - 21) / 2.5, evm))
    if stem in ("AFIR71", "PKIR71"):
        marr[:] = True
    q = rng.random(n) * evm
    ms = np.where(~marr, 0, np.where(q < sh.separated / 2, 4, np.where(q < sh.separated, 5, np.where(q < sh.separated + sh.widowed, 3, 1))))
    union, sep = ms == 1, ms >= 4
    sch = np.clip(np.round(1.5 + .8 * z + rng.normal(0, .6, n)), 0, 3)
    wealth = np.clip(np.floor(sg(1.2 * (.6 * z + .8 * rng.normal(size=n))) * 5) + 1, 1, 5)
    work = rng.random(n) < sg(-.3 + .8 * sep)
    past = ~work & (rng.random(n) < .05)                     # worked earlier in the past 12 months
    cash = (work | past) & (rng.random(n) < .75)
    k = rng.integers(0, 4, n)
    say = np.where(rng.random((3, n)) < sg(.9 + .4 * z), rng.integers(1, 3, (3, n)), rng.integers(4, 6, (3, n)))
    one = rng.integers(0, 3, n)                             # at least one decision with a say, then the published share without any
    say[one, np.arange(n)] = rng.integers(1, 3, n)
    none = rng.random(n) < sg(-.5 * z + shift(-.5 * z, sh.no_say))
    say = np.where(none, rng.integers(4, 6, (3, n)), say)
    nosay = union & (say >= 4).all(axis=0)
    father = rng.random(n) < .2
    drinks = marr & (rng.random(n) < .35)
    rural = rng.random(n) < sg(.5 - .8 * z)
    beat = rng.random((5, n)) < sg(-1 - .4 * z)
    wid, never = ms == 3, ~marr
    g = dict(union=union, separated=sep, widowed=wid, never=never, cash=cash, idle=~(work | past), school=sch, wealth=wealth)
    want = lambda pre: pd.Series({k: df[f"{pre}_{k}"] for k in ("separated", "widowed", "never", "cash", "school", "wealth")})
    risk = .7 * father + 1.0 * drinks + .25 * beat.sum(0) / 2
    lv = calibrate(g, want("sv"), [(np.ones(n, bool), prev)], risk) + risk + u
    v = rng.random(n) < sg(lv + shift(lv, prev))
    sv_only = v & (rng.random(n) < only)
    lt = np.zeros(n)
    if SIZE[scen]:
        lt[v] = SIZE[scen] * calibrate({k: a[v] for k, a in g.items()}, want("tell"), [(m[v], 1 - s) for m, s in zip((v & ~sv_only, sv_only), told_no_one) if m.any()])
    lt += u2
    told, help_ = np.zeros(n, bool), np.zeros(n, bool)
    for m, s, h in zip((v & ~sv_only, sv_only), told_no_one, helped):
        if m.any():
            told[m] = rng.random(m.sum()) < sg(lt[m] + shift(lt[m], 1 - s))
            help_[m] = told[m] & (rng.random(m.sum()) < h / (1 - s))
    by_other = v & (~marr | (rng.random(n) < .1))
    by_partner = v & marr & (~by_other | (rng.random(n) < .3))
    pv = (v & ~sv_only) | (~v & (rng.random(n) < .15))
    pv_p, pv_o = pv & marr, pv & ~marr
    pv_only = pv & ~v
    told_pv = pv_only & (rng.random(n) < .35); help_pv = told_pv & (rng.random(n) < .5)
    d = {"CASEID": [f"{i:15d}" for i in range(n)], "V000": np.full(n, 6.), "V001": psu + 1., "V002": rng.integers(1, 90, n) * 1.,
         "V003": np.full(n, 2.), "V005": rng.lognormal(0, .3, n).round(6) * 1e6, "V007": np.full(n, 2016.), "V012": age * 1.,
         "V013": (age - 10) // 5 * 1., "V021": psu + 1., "V022": st + 1., "V023": st + 1., "V024": st % 7 + 1., "V025": rural + 1.,
         "V044": np.ones(n), "V106": sch, "V107": np.full(n, 3.), "V133": np.clip(sch * 5 + k - 1, 0, 20), "V149": sch,
         "V155": np.where(sch >= 2, np.nan, np.where(sch == 0, 0., rng.integers(0, 3, n))),
         "V157": rng.integers(0, 3, n) * 1., "V158": rng.integers(0, 3, n) * 1., "V159": rng.integers(0, 4, n) * 1., "V190": wealth, "V191": z,
         "V201": np.where(marr, np.minimum(k, (age - 15) // 3), 0) * 1., "V213": (union & (rng.random(n) < .06)) * 1., "V218": k * 1.,
         "V501": ms * 1., "V502": np.where(ms == 0, 0, np.where(union, 1, 2)) * 1., "V511": np.where(marr, np.clip(age - rng.integers(1, 15, n), 10, 40), np.nan),
         "V701": np.where(marr, np.clip(sch + rng.integers(-1, 2, n), 0, 3), np.nan), "V705": np.where(marr, rng.integers(0, 9, n), np.nan),
         "V714": work * 1., "V730": np.where(union, age + rng.integers(-2, 14, n), np.nan), "V731": np.where(work, 2., np.where(past, 1., 0.)),
         "V741": np.where(work | past, np.where(cash, rng.integers(1, 3, n), np.where(rng.random(n) < .5, 0, 3)), np.nan)}
    for a, b in zip("ABD", say):
        d[f"V743{a}"] = np.where(union, b, np.nan)
    for a, b in zip("ABCDE", beat):
        d[f"V744{a}"] = np.where(rng.random(n) < .02, 8, b * 1.)
    for a in "BCDF":
        d[f"V467{a}"] = rng.integers(1, 3, n) * 1.
    d["D005"] = d["V005"] * rng.lognormal(0, .3, n)
    for a in "ABCDE":
        d[f"D101{a}"] = np.where(marr, rng.random(n) < .2, np.nan)
    code = lambda yes: np.where(marr, np.where(yes, rng.choice([1., 2., 3.], n), 0.), np.nan)
    first = rng.random(n) < .7
    items = {"H": by_partner & first, "I": by_partner & (~first | (rng.random(n) < .4))}
    lab = {"D105H": "Ever been physically forced into unwanted sex by husband/partner",
           "D105I": "Ever been forced into other unwanted sexual acts by husband/partner",
           "D105J": "Ever had arm twisted or hair pulled by husband/partner"}
    d["D105H"], d["D105I"] = code(items["H"]), code(items["I"])
    for i, a in enumerate("ABCDEFGJ"):
        d[f"D105{a}"] = code(pv_p & ((k == i % 4) | (a == "A")))
    if stem == "PHIR52":
        d["D105K"], lab["D105K"] = code(marr & (rng.random(n) < .03)), "CS Ever tried or attempted to force sexual intercourse"
        d["D105L"], lab["D105L"] = code(marr & (rng.random(n) < .03)), "CS Ever persuaded or threatened to have sexual intercourse"
        for a, b in (("A", "physically"), ("B", "verbally")):
            d[f"D119{a}"], lab[f"D119{a}"] = np.where(v | pv, rng.random(n) < .25, np.nan), f"CS Fought back {b}"
    elif stem not in ("IAIR52", "NPIR61", "TLIR61"):
        d["D105K"], lab["D105K"] = code(items["I"] & (k == 1)), "Ever been physically forced to perform sexual acts respondent didn't want to"
    d["D108"] = np.where(marr, by_partner * 1., np.nan)
    d["D113"] = np.where(marr, drinks * 1., np.nan); d["D114"] = np.where(drinks, rng.integers(0, 3, n), np.nan)
    d["D115Y"] = np.where(pv_o, 0., 1.); d["D118Y"] = np.where(d["V201"] > 0, 1., np.nan)
    d["D121"] = np.where(rng.random(n) < .05, 8., father * 1.)
    d["D124"] = np.zeros(n); d["D125"] = np.where(by_other, 1., np.where(rng.random(n) < .004, 3., 0.))
    base = v | pv
    h = help_ | help_pv
    kind = rng.random(n)
    for a, lo, hi, t in (("F", 0, .55, "own family"), ("J", .5, .8, "friend"), ("XB", .8, .84, "social service organisation"),
                         ("XE", .84, .95, "police"), ("XG", .95, .96, "lawyer"), ("XH", .96, 1, "doctor")):
        d[f"D119{a}"] = np.where(base, h & (kind >= lo) & (kind < hi), np.nan); lab[f"D119{a}"] = f"Sought help from: {t}"
    d["D119Y"] = np.where(base, ~h, np.nan); lab["D119Y"] = "Sought help from: no one"
    d["D128"] = np.where(base & ~h, (told | told_pv) * 1., np.nan); lab["D128"] = "Ever told anyone else about violence"
    d = pd.DataFrame(d)
    if root is None:
        return d, {c: lab.get(c, c) for c in d}
    extra = d.sample(frac=.2, random_state=j).copy()            # women who were not selected for the violence module
    extra[[c for c in d if c.startswith("D")]] = np.nan; extra["V044"] = 0.
    d = pd.concat([d, extra], ignore_index=True)
    out = root / "data_raw"
    sav = out / f"{stem}FL.SAV"
    pyreadstat.write_sav(d, str(sav), column_labels={c: lab.get(c, c) for c in d})
    with zipfile.ZipFile(out / f"{stem}SV.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z_:
        z_.write(sav, sav.name)
    sav.unlink()
    return dict(file=stem, women=n, violence=int(v.sum()), told=int(told.sum()), sought_help=int(help_.sum()), sexual_only=int((v & ~pv).sum()))


if __name__ == "__main__":
    root, scale, scen = Path(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
    (root / "data_raw").mkdir(parents=True, exist_ok=True)
    r = Parallel(n_jobs=4)(delayed(survey)(j, s[0], s[2], root, scale, scen) for j, s in enumerate(C.SURVEYS))
    pd.DataFrame(r).to_csv(root / "truth.csv", index=False)
    print(pd.DataFrame(r).drop(columns="file").sum().to_dict())
