"""Bootstrap over primary sampling units, standard errors, intervals, p-values and the Holm correction."""
import os, pathlib
import joblib
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm
import config as C, engine as E

JOBS = int(os.environ.get("DHS_JOBS", 6))


def mark(st, kw):
    """A code for one combination of Python code, settings and data. A saved piece is used again only when its code matches."""
    here = pathlib.Path(__file__).parent
    code = [(here / f).read_text() for f in ("config.py", "enet.py", "engine.py")]
    settings = (type(st).__name__, st.lam, st.a, st.lam_e, st.a_e, st.drop_hidden, st.borrow, st.weights, st.within, st.K, tuple(st.names), repr(sorted(kw.items())))
    return joblib.hash([code, settings, st.Z, st.V, st.T, st.w, st.fold, st.f, *(st.d[c].astype(str).to_numpy(object).astype(str) for c in ("psu", "stratum"))])[:12]


def chunk(st, folder, bs, kw):
    f = folder / f"{bs[0]:04d}_{len(bs)}.parquet"
    if not f.exists():                                     # a stopped run continues where it ended
        t = f.with_suffix(f".{os.getpid()}.part")
        pd.DataFrame([E.replicate(st, b, **kw) for b in bs]).to_parquet(t)
        t.replace(f)                                       # a piece appears only when it is complete
    return pd.read_parquet(f)


def bootstrap(st, tag, B, size=10, **kw):
    """Refit every model in B bootstrap samples. The first fit on the full sample supplies the starting values."""
    folder = C.DATA / "boot" / f"{tag}_{mark(st, kw)}"
    folder.mkdir(parents=True, exist_ok=True)
    base = st.statistics(st.run(**kw), st.w)
    d, st.d = st.d, None                                   # the table itself is not needed and is slow to send
    parts = [list(range(i, min(i + size, B))) for i in range(0, B, size)]
    reps = pd.concat(Parallel(n_jobs=JOBS)(delayed(chunk)(st, folder, p, kw) for p in parts), ignore_index=True)
    st.d = d
    return pd.Series(base), reps


def summary(est, base, reps):
    """Estimates with bootstrap standard errors, 95% confidence intervals and two-sided p-values.

    est comes from all 100 random draws. base uses the fewer draws of the bootstrap samples, and the
    deviations of the samples from base give the sampling error. The interval is the estimate plus and minus
    1.96 standard errors, which is consistent with the p-value. shift is the average deviation from base.
    """
    est = pd.Series(est)
    names = [n for n in est.index if n in reps.columns]
    dev = reps[names] - base[names]
    t = pd.DataFrame({"estimate": est[names], "se": dev.std(ddof=1)})
    t["low"], t["high"] = t.estimate - 1.96 * t.se, t.estimate + 1.96 * t.se
    t["p"] = 2 * norm.sf((t.estimate / t.se).abs())
    t["shift"] = dev.mean()
    return t.rename_axis("statistic")


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    a = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o]).clip(max=1)
    out = np.empty(len(p))
    out[o] = a
    return out


HYPOTHESES = {"H1": ("H1", -1), "H2": ("H2", -1), "H3a": ("H3 union", -1), "H3b": ("H3 nocash", -1), "H3c": ("H3 nosay", -1),
              "H4": ("H4 above random telling, corrected approved 40", 1)}


def hypothesis_table(t):
    h = t.loc[[v[0] for v in HYPOTHESES.values()]].copy()
    h.insert(0, "hypothesis", list(HYPOTHESES))
    h["expected_sign"] = [v[1] for v in HYPOTHESES.values()]
    h["p_holm"] = holm(h.p)
    h["supported"] = (h.p_holm < 0.05) & (np.sign(h.estimate) == h.expected_sign)
    return h
