"""Standard errors for the tree models, with the trees trained again in every bootstrap sample.
Usage: python3 step10_trees_bootstrap.py forest|boosting [B]

Step 6 trains the trees once, and the averages of step 6 have no p-value. The analysis in this file trains the disclosed-cases
model and the random-cases model again in B bootstrap samples and gives standard errors for H1, H2 and H3a to H3c. The file
also treats 20 random selections of cases as if the selected women had told someone, which shows the average estimate of the
tree models when telling is random. The analysis was added after the estimates of step 6 were known and is post hoc.
"""
import sys
import numpy as np, pandas as pd
import config as C, engine as E, inference as I
from step6_trees import Trees

KEEP = ["H1", "change told", "H2", "H3 union", "H3 nocash", "H3 nosay"]


def main(kind, B=100, draws=20):
    st = Trees(E.women(), **E.tuning())
    st.kind = kind
    R = st.run(draws=range(draws), all_cases=False, versions=())
    est = pd.Series(st.statistics(R, st.w))
    p = st.placebo(R, st.w)
    print(kind, est[KEEP].round(3).to_string(), sep="\n")
    print(pd.DataFrame({"mean": p.mean(), "sd": p.std(), "se of mean": p.std() / len(p) ** 0.5}).round(3).to_string())
    st.jobs = 1                                            # the bootstrap samples already run in parallel
    base, reps = I.bootstrap(st, f"trees_{kind}", B, size=4, draws=range(3), all_cases=False, versions=())
    t = I.summary(est, base, reps)
    t["at_random"] = p.mean().reindex(t.index)             # the average estimate when telling is random
    t["at_random_se"] = (p.std() / len(p) ** 0.5).reindex(t.index)
    t.insert(0, "check", kind)
    t.to_csv(C.TAB / f"trees_bootstrap_{kind}.csv")
    print(t.loc[KEEP].drop(columns="check").round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1], *map(int, sys.argv[2:]))
