"""Random forest and gradient-boosted trees in place of the elastic-net models. Usage: python3 step6_trees.py forest|boosting

The bootstrap for these models draws sampling units again but does not refit the trees, which the table states.
"""
import sys
import config as C, engine as E, inference as I
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier


class Trees(E.Study):
    kind = "boosting"
    jobs = I.JOBS

    def learn(self, key, j, y, w, tr, boot):
        if not hasattr(self, "columns"):
            self.columns = (self.Z - self.Z.min(axis=0)).astype(np.float32)
        i = np.where(tr & (w > 0))[0]
        if self.kind == "forest":
            m = RandomForestClassifier(200, min_samples_leaf=50, max_features="sqrt", max_samples=0.3, n_jobs=self.jobs, random_state=C.SEED)
        else:
            m = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=150, max_leaf_nodes=15, min_samples_leaf=100,
                                               l2_regularization=1.0,
                                               early_stopping=False, random_state=C.SEED)
        m.fit(self.columns[i], y[i].astype(int), sample_weight=w[i])
        p = m.predict_proba(self.columns[self.cut[j]:self.cut[j + 1]])[:, 1]
        # women with equal predictions are put in random order, and the result is in log odds as in the elastic net
        p = np.clip(p, 1e-6, 1 - 1e-6) + np.random.default_rng([C.SEED, j]).random(len(p)) * 1e-9
        return np.log(p / (1 - p))


def main(kind, B=1000, draws=10, splits=5):
    """The trees are fitted once. The bootstrap changes only the weights of women in the averages, so the standard errors do not
    include the variation that comes from training, and no p-value is reported."""
    st = Trees(E.women(), **E.tuning())
    st.kind = kind
    R = st.run(draws=range(draws), splits=range(splits), null=range(splits))
    est = pd.Series(st.statistics(R, st.w))
    reps = pd.DataFrame([st.statistics(R, st.boot_weights(np.random.default_rng([C.SEED, 11, b]))) for b in range(B)])
    t = I.summary(est, est, reps)
    t[["low", "high", "p"]] = np.nan
    t.insert(0, "check", kind)
    t.to_csv(C.TAB / f"check_trees_{kind}.csv")
    print(kind, t.loc[[v[0] for v in I.HYPOTHESES.values()], ["estimate", "se"]].round(2).T.to_string())


if __name__ == "__main__":
    main(sys.argv[1], *map(int, sys.argv[2:]))
