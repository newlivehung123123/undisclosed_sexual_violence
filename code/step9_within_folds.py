"""Post hoc analysis with risk ranks calculated within country and fold. Usage: python3 step9_within_folds.py [B]

The risk of a woman comes from models trained on the four folds that exclude her. The approved risk rank compares women
from all five folds of a country, and the five folds have five different models. A woman who is selected as a case
increases the predicted risk of similar women in the other folds, and her own prediction stays the same. Selected women,
therefore, receive a slightly lower average rank than women who are not selected, even when telling is random. This
analysis ranks women only against women of the same country and the same fold, whose risks come from the same model.
The analysis was added after the point estimates were calculated and before any standard error existed.
"""
import sys
import numpy as np, pandas as pd
import config as C, engine as E, inference as I


class WithinFolds(E.Study):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.byg = [i for g in range(self.G) for f in range(self.K) if len(i := np.where((self.g == g) & (self.fold == f))[0])]


def main(B):
    st = WithinFolds(E.women(), **E.tuning())
    R = st.run(draws=range(C.DRAWS), splits=range(10), null=range(20))
    est = pd.Series(st.statistics(R, st.w))
    p = st.placebo(R, st.w)
    p.to_csv(C.TAB / "within_folds_placebo_draws.csv", index=False)
    print(pd.DataFrame({"mean": p.mean(), "sd": p.std(), "se of mean": p.std() / len(p) ** 0.5}).round(3).to_string())
    print(est[["H1", "change told", "H2", "H3 union", "H3 nocash", "H3 nosay"]].round(3).to_string())
    est.rename("estimate").rename_axis("statistic").to_csv(C.TAB / "within_folds_estimates.csv")
    if B:
        base, reps = I.bootstrap(st, "within_folds", B, draws=range(5), splits=range(3), null=range(3))
        t = I.summary(est, base, reps)
        t.to_csv(C.TAB / "within_folds.csv")
        print(I.hypothesis_table(t).round(4).to_string())


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200)
