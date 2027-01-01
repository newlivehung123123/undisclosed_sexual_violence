"""Choose the strength and the type of the penalty by five-fold cross-validation (weighted log loss).

The values chosen for the disclosed-cases model are used for all four models, so that the models differ
only in the cases on which they are trained. The model for telling has its own penalty.
"""
import json
import os
import numpy as np, pandas as pd
from joblib import Parallel, delayed
import config as C, enet, engine as E

LAM = np.logspace(-2, -5.5, 8)
LAM_TELLING = np.logspace(0, -3.5, 8)       # the telling model needs a stronger penalty, so its grid starts at 1
ALPHA = (0.1, 0.5, 1.0)


def loss(s, y, w):
    return np.average(np.logaddexp(0, s) - y * s, weights=w)


def path(st, label, a):
    """Cross-validated loss for every penalty strength, from strong to weak."""
    if label == "telling":
        X, y, fold, w = st.XV, st.T[st.iv].astype(float), st.foldV, st.w[st.iv]
    else:
        X, fold, w = st.X, st.fold, st.w
        y = {"disclosed": st.T, "all": st.V, "random": st.draw(0)}[label].astype(float)
    grid = LAM_TELLING if label == "telling" else LAM
    s = np.empty((len(grid), len(y)))
    for j in range(st.K):
        tr, start = fold != j, None
        sd = enet.spread(X, w / w[tr].sum(), tr, st.k)
        for i, lam in enumerate(grid):
            b0, b, _ = enet.fit(X, y, w, tr, st.k, lam, a, sd=sd, start=start)
            start = (b0, b)
            s[i, ~tr] = enet.predict(X.Z[~tr], b0, b)
    return [dict(label=label, a=a, lam=lam, loss=loss(s[i], y, w)) for i, lam in enumerate(grid)]


if __name__ == "__main__":
    st = E.Study(E.women())
    jobs = [(l, a) for l in ("all", "disclosed", "random", "telling") for a in ALPHA]
    t = pd.DataFrame(sum(Parallel(n_jobs=int(os.environ.get("DHS_JOBS", 6)))(delayed(path)(st, *x) for x in jobs), []))
    t.to_csv(C.TAB / "tuning.csv", index=False)
    best = t.loc[t.groupby("label")["loss"].idxmin()].set_index("label")
    print(best)
    (C.TAB / "tuning.json").write_text(json.dumps(dict(lam=best.lam["disclosed"], a=best.a["disclosed"],
                                                       lam_e=best.lam["telling"], a_e=best.a["telling"])))
