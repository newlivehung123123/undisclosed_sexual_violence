"""Estimates for India alone when telling someone is random.
Usage: python3 step11_india_random_telling.py [DRAWS]

The sensitivity check with India alone (step 5) gives negative estimates for H1, H2 and H3b. The analysis in this file selects
the disclosed cases of India at random DRAWS times and estimates H1, H2 and H3a to H3c for every random selection. The average
over the random selections shows the estimate to expect in India when telling is random. The analysis was added after the
estimates of step 5 were known and is post hoc.
"""
import sys
import numpy as np, pandas as pd
import config as C, engine as E


def main(draws=100):
    d = E.women()
    st = E.Study(d[d.country == "India"], **E.tuning())
    R = st.run(draws=range(draws), all_cases=False, versions=())
    est, p = pd.Series(st.statistics(R, st.w)), st.placebo(R, st.w)
    t = pd.DataFrame({"estimate": est.reindex(p.columns), "average at random": p.mean(), "sd": p.std(), "se of average": p.std() / len(p) ** 0.5})
    t["p_placebo"] = [(1 + ((p[c] - p[c].mean()).abs() >= abs(est[c] - p[c].mean())).sum()) / (len(p) + 1) for c in p.columns]
    t["selections"] = len(p)
    t.to_csv(C.TAB / "india_random_telling.csv")
    print(t.round(3).to_string())


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
