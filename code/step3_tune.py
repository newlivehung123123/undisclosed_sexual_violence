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
ALPHA = (0.1, 0.5, 1.0)


def loss(s, y, w):
    return np.average(np.logaddexp(0, s) - y * s, weights=w)


def path(st, label, a):
    """Cross-validated loss for every penalty strength, from strong to weak."""
    if label == "telling":
        Z, y, fold, w = st.ZV, st.T[st.iv].astype(float), st.foldV, st.w[st.iv]
    else:
        Z, fold, w = st.Z, st.fold, st.w
        y = {"disclosed": st.T, "all": st.V, "random": st.draw(0)}[label].astype(float)
    s = np.empty((len(LAM), len(y)))
    for j in range(st.K):
        tr, start = fold != j, None
        sd = enet.spread(Z, w / w[tr].sum(), tr, st.k)
        for i, lam in enumerate(LAM * (10 if label == "telling" else 1)):
            b0, b, _ = enet.fit(Z, y, w, tr, st.k, lam, a, sd=sd, start=start)
            start = (b0, b)
            s[i, ~tr] = enet.predict(Z[~tr], b0, b)
    return [dict(label=label, a=a, lam=lam * (10 if label == "telling" else 1), loss=loss(s[i], y, w)) for i, lam in enumerate(LAM)]


if __name__ == "__main__":
    st = E.Study(E.women())
    jobs = [(l, a) for l in ("all", "disclosed", "random", "telling") for a in ALPHA]
    t = pd.DataFrame(sum(Parallel(n_jobs=int(os.environ.get("DHS_JOBS", 6)))(delayed(path)(st, *x) for x in jobs), []))
    t.to_csv(C.TAB / "tuning.csv", index=False)
    best = t.loc[t.groupby("label")["loss"].idxmin()].set_index("label")
    print(best)
    (C.TAB / "tuning.json").write_text(json.dumps(dict(lam=best.lam["disclosed"], a=best.a["disclosed"],
                                                       lam_e=best.lam["telling"], a_e=best.a["telling"])))
