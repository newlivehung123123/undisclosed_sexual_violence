"""The four models, the risk ranks and the test statistics.

Every script that trains models uses the class Study below. A Study holds one sample
of women, one definition of sexual violence and one definition of telling.
"""
import json
import config as C, enet
import numpy as np, pandas as pd

FIRST = ["p_age", "p_school", "p_literacy", "p_wealth", "p_urban", "p_marital", "p_union_age", "p_children",
         "p_pregnant", "p_work", "p_say", "p_beating", "p_newspaper", "p_radio", "p_tv", "p_care_permission",
         "p_care_money", "p_care_distance", "p_care_alone", "p_partner_age", "p_partner_school", "p_partner_work"]
SECOND = ["q_drink", "q_control", "q_father"]
# the six predictors that show whether a woman is married, or that have an own category for women who are not married
MARITAL = ["p_marital", "p_union_age", "p_say", "p_partner_age", "p_partner_school", "p_partner_work"]
NO_MARITAL = [p for p in FIRST if p not in MARITAL]
TERMS = ["union", "nocash", "nosay", "schooling", "wealth", "widowed", "never"]
GROUPS = [("In a union", "union", 1), ("Separated or divorced", "separated", 1), ("Widowed", "widowed", 1),
          ("Never married", "never", 1), ("Paid work for cash", "nocash", 0), ("No paid work for cash", "nocash", 1),
          ("No say in decisions", "nosay_u", 1), ("Say in at least one decision", "nosay_u", 0),
          ("No schooling", "p_school", "none"), ("Primary schooling", "p_school", "primary"),
          ("Secondary schooling", "p_school", "secondary"), ("Higher education", "p_school", "higher"),
          ("Poorest fifth", "p_wealth", "poorest"), ("Richest fifth", "p_wealth", "richest"),
          ("Urban", "p_urban", "urban"), ("Rural", "p_urban", "rural")]


def women():
    return pd.read_parquet(C.DATA / "women.parquet")


def assign_folds(d, seed=C.SEED):
    """Put the primary sampling units of every survey at random into five groups of equal size."""
    rng = np.random.default_rng(seed)
    out = {}
    for _, p in d.groupby("file", sort=True)["psu"]:
        u = np.sort(p.unique())
        out.update(zip(rng.permutation(u), np.arange(len(u)) % C.FOLDS))
    return d["psu"].map(out).to_numpy()


def encode(d, preds):
    """Matrix holding, for every woman and predictor, the number of the column that equals 1."""
    Z, names = [], []
    for p in preds:
        c = pd.Categorical(d[p].astype(str))
        Z.append(c.codes.astype(np.int32) + len(names))
        names += [f"{p}={v}" for v in c.categories]
    return np.column_stack(Z).astype(np.int32), names


class Study:
    def __init__(self, d, preds=FIRST, violence="sv", telling="told", lam=1e-3, a=0.5, lam_e=1e-3, a_e=0.5,
                 weights="equal", by_country_folds=False, drop_hidden=False, survey_terms=True, within=None):
        d = d.copy()
        d["fold"] = pd.factorize(d["country"], sort=True)[0] if by_country_folds else assign_folds(d)
        d = d.sort_values(["fold", "country", "file"], kind="stable").reset_index(drop=True)
        self.d, self.lam, self.a, self.lam_e, self.a_e = d, lam, a, lam_e, a_e
        self.drop_hidden, self.borrow = drop_hidden, True
        self.fold = d["fold"].to_numpy()
        self.K = int(self.fold.max()) + 1
        self.cut = np.searchsorted(self.fold, np.arange(self.K + 1))
        terms = list(preds) + (["file"] if survey_terms and not by_country_folds and d["file"].nunique() > 1 else [])
        self.Z, self.names = encode(d, terms)
        self.k = len(self.names)
        self.V = d[violence].to_numpy() == 1
        self.T = self.V & (d[telling].to_numpy() == 1)
        self.hid = self.V & ~self.T
        self.countries = sorted(d["country"].unique())
        self.g = d["country"].map({c: i for i, c in enumerate(self.countries)}).to_numpy()
        self.files = sorted(d["file"].unique())
        self.f = d["file"].map({c: i for i, c in enumerate(self.files)}).to_numpy()
        self.G = len(self.countries)
        self.byg = [np.where(self.g == i)[0] for i in range(self.G)]
        self.weights = weights
        self.dw = d["dweight"].to_numpy(float) if weights != "population" else d["popweight"].to_numpy(float)
        self.w = self.balance(self.dw)
        self.iv = np.where(self.V)[0]
        self.foldV = self.fold[self.iv]
        self.X, self.XV = enet.Groups(self.Z), enet.Groups(self.Z[self.iv])
        u = self.f[self.iv] * self.K + self.foldV
        self.within = within
        if within is not None:                           # random cases also selected separately within this 0/1 column
            u = u * 2 + (d[within].to_numpy()[self.iv] == 1)
        self.pools = [self.iv[u == x] for x in np.unique(u)]
        self.strata()
        self.regression()
        self.groups()
        self.cache, self.moved, self.now = {}, {}, {}

    # ---- weights
    def balance(self, w):
        """Every country the same total, every survey the same total within a country, DHS weights within a survey."""
        if self.weights == "population":
            return w * len(w) / w.sum()
        tot = np.bincount(self.f, w, len(self.files))
        first = pd.Series(self.g).groupby(self.f).first().to_numpy()
        n_s = np.bincount(first, minlength=self.G)
        return w / tot[self.f] / n_s[self.g] * len(w) / self.G

    def strata(self):
        """Primary sampling units by stratum. Strata with one unit are joined within the survey."""
        p = self.d.drop_duplicates("psu")[["psu", "stratum", "file"]].reset_index(drop=True)
        n = p.groupby("stratum")["psu"].transform("size")
        p.loc[n == 1, "stratum"] = p["file"] + "_single"
        self.psu = self.d["psu"].map(dict(zip(p["psu"], range(len(p))))).to_numpy()
        self.by_stratum = [v.to_numpy() for _, v in p.groupby("stratum").groups.items()]
        self.n_psu = len(p)

    def boot_weights(self, rng):
        """Draw n - 1 of the n units of every stratum with replacement and rescale (Rao and Wu)."""
        m = np.ones(self.n_psu)
        for u in self.by_stratum:
            n = len(u)
            if n > 1:
                m[u] = np.bincount(rng.integers(0, n, n - 1), minlength=n) * n / (n - 1)
        return self.balance(self.dw * m[self.psu])

    # ---- models
    def learn(self, key, j, y, w, tr, boot):
        """Fit one model on the women in tr and return predicted log-odds for the women in group j."""
        family = {"random": "disclosed", "corrected": "all"}.get(key[0])
        old = self.cache.get((key, j))
        # A fit may borrow the second derivatives of an earlier fit. The solution is the same and is found faster.
        near = self.cache.get((family, j)) if self.borrow else None
        if boot and old is not None:
            # start from the full-sample solution plus the movement of the related model in this bootstrap sample
            b0, b, H, _ = old
            sd = enet.spread(self.X, w / w[tr].sum(), tr, self.k)      # as in a complete refit
            m = self.moved.get((family, j), (0.0, 0.0))
            b0, b, _ = enet.fit(self.X, y, w, tr, self.k, self.lam, self.a, start=(b0 + m[0], b + m[1]), H=H, sd=sd,
                                tol=1e-6, step_tol=3e-3)
            self.moved[(key, j)] = (b0 - old[0], b - old[1])
        elif near is not None:
            sd, H = enet.spread(self.X, w / w[tr].sum(), tr, self.k), near[2]
            b0, b, _ = enet.fit(self.X, y, w, tr, self.k, self.lam, self.a, start=near[:2], H=H, sd=sd)
        else:
            sd = enet.spread(self.X, w / w[tr].sum(), tr, self.k)
            b0, b, H = enet.fit(self.X, y, w, tr, self.k, self.lam, self.a, sd=sd, start=None if old is None else old[:2])
        if not boot:
            self.cache[(key, j)] = (b0, b, H, sd)
        self.now[(key, j)] = (b0, b)                       # the latest fit, also inside a bootstrap sample
        return enet.predict(self.Z[self.cut[j]:self.cut[j + 1]], b0, b)

    def scores(self, key, y, w, use=None, boot=False):
        """Predicted log-odds from models that never saw the woman's own group of sampling units."""
        s = np.empty(len(y))
        for j in range(self.K):
            tr = self.fold != j
            s[self.cut[j]:self.cut[j + 1]] = self.learn(key, j, y, w, tr if use is None else tr & use, boot)
        return s

    def telling(self, key, j, surv, w, boot, told):
        """Probability of telling for every woman, learned from surveyed women who reported violence."""
        tr = surv[self.iv] & (self.foldV != j)
        old = self.cache.get((key, j))
        b0, b, _ = enet.fit(self.XV, told[self.iv].astype(float), w[self.iv], tr, self.k, self.lam_e, self.a_e, start=old)
        if not boot:
            self.cache[(key, j)] = (b0, b)
        return 1 / (1 + np.exp(-enet.predict(self.Z, b0, b)))

    def constant(self, j, surv, w, told, base):
        """Elkan and Noto (2008) with one probability of telling per survey, taken from the surveyed women."""
        tr = self.fold != j
        i = np.where(surv & tr & self.V)[0]
        c = np.bincount(self.f[i], w[i] * told[i], len(self.files)) / np.maximum(np.bincount(self.f[i], w[i], len(self.files)), 1e-12)
        c = np.clip(c, 0.05, 1)[self.f]
        b0, b = self.now[(base, j)]                        # disclosed-cases model of the same sample of women
        g = np.exp(enet.predict(self.Z, b0, b))          # odds of being a disclosed case
        return np.where(told, 1.0, np.minimum((1 - c) / c * g, 1.0))

    def corrected(self, split, share, w, version="approved", boot=False, r=None):
        """Model trained on disclosed cases and corrected with the answers of a random share of women.

        With a number r, the women in random selection r are treated as the women who told someone. The correction
        then runs on a selection of cases without label bias.
        """
        T, tag, base = (self.T, (), "disclosed") if r is None else (self.draw(r), (r,), ("random", r))
        surv = np.random.default_rng([C.SEED, 7, split]).random(len(w)) < share
        s = np.empty(len(w))
        for j in range(self.K):
            y, ww, train = T.astype(float), w, self.fold != j
            if version == "constant":
                y = self.constant(j, surv, w, T, base)
            elif version == "survey":                    # surveyed women only, without the disclosed cases of other women
                y, train = self.V.astype(float), train & surv
            elif version == "answers":                   # survey answers and disclosed cases, no weights
                y = np.where(surv, self.V, T).astype(float)
            else:
                inv = 1 / np.clip(self.telling(("telling", share, split, *tag), j, surv, w, boot, T), 0.1, 1)
                if version == "approved":
                    y = np.where(surv, self.V, T).astype(float)
                    ww = w * np.where(T & ~surv, inv, 1)
                elif version == "weights":               # weights only, no answers used as training cases
                    ww = w * np.where(T, inv, 1)
                elif version == "unbiased":              # Bekker et al. (2020): the added weight is taken from the non-cases
                    y = np.where(T, inv, 0.0)
            s[self.cut[j]:self.cut[j + 1]] = self.learn(("corrected", version, share, split, *tag), j, y, ww, train, boot)
        return s

    def draw(self, r):
        """Random selection of cases, with as many cases as women who told someone in every survey and fold.

        Equal numbers in every fold make the selection in the training folds independent of whether a woman in the
        test fold was selected.
        """
        rng = np.random.default_rng([C.SEED, 3, r])
        out = np.zeros(len(self.V), bool)
        for v in self.pools:
            out[rng.choice(v, int(self.T[v].sum()), replace=False)] = True
        return out

    def ranks(self, s, w):
        """Weighted percentile, 0 to 100, among women in the same country."""
        r = np.zeros(len(s), np.float32)
        for i in self.byg:
            i = i[w[i] > 0]                                    # a bootstrap sample excludes some women
            o = i[np.argsort(s[i], kind="stable")]
            c = np.cumsum(w[o])
            r[o] = (c - w[o] / 2) / c[-1] * 100
        return r

    # ---- statistics
    def regression(self):
        d = self.d
        X = pd.DataFrame({"union": d["union"], "nocash": d["nocash"], "nosay": d["nosay"], "schooling": d["school_years"],
                          "wealth": d["wealth"], "widowed": d["widowed"], "never": d["never"]}, dtype=float)
        ok = X.notna().all(axis=1).to_numpy() & self.V
        self.reg_i = np.where(ok)[0]
        self.reg_X = np.column_stack([X.to_numpy()[ok], np.eye(len(self.files))[self.f[ok]]])

    def slopes(self, diff, keep, w, alone=False):
        """Weighted least squares of the change in risk rank, every country with the same total weight."""
        m = keep[self.reg_i]
        i, X = self.reg_i[m], self.reg_X[m]
        q = w[i] / np.maximum(np.bincount(self.g[i], w[i], self.G), 1e-12)[self.g[i]]
        k = len(TERMS)
        A, c = X.T @ (X * q[:, None]), X.T @ (q * diff[i])
        fe = list(range(k, X.shape[1]))
        solve = lambda s: np.linalg.lstsq(A[np.ix_(s, s)], c[s], rcond=1e-10)[0]
        if not alone:
            return solve(list(range(k)) + fe)[:k]
        sets = {"union": [0, 5, 6], "nocash": [1], "nosay": [0, 2, 5, 6], "schooling": [3], "wealth": [4], "widowed": [0, 5, 6], "never": [0, 5, 6]}
        return [solve(sets[t] + fe)[sets[t].index(n)] for n, t in enumerate(TERMS)]

    def mean(self, x, i, w):
        """Weighted mean of x among the women in i, one value per country."""
        g, u = self.g[i], w[i]
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.bincount(g, u * x[i], self.G) / np.bincount(g, u, self.G)

    def contrast(self, diff, hid, told, w):
        """H1, H2 and the H3 coefficients for a given split of cases into women who told and women who did not."""
        return self.mean(diff, hid, w), self.mean(diff, told, w), self.slopes(diff, np.isin(np.arange(len(w)), hid), w)

    def placebo(self, R, w):
        """Treat every random selection of cases as if the selected women had told someone."""
        r = R["random"]
        tot = np.sum(r, axis=0)
        rows = []
        for k in range(len(r)):
            y = self.draw(k)
            h, t, b = self.contrast(r[k] - (tot - r[k]) / (len(r) - 1), np.where(self.V & ~y)[0], np.where(y)[0], w)
            rows.append([np.nanmean(h), np.nanmean(h - t), *b[:3]])
        return pd.DataFrame(rows, columns=["H1", "H2", "H3 union", "H3 nocash", "H3 nosay"])

    def groups(self):
        d = self.d
        x = {"separated": (d["p_marital"] == "separated").astype(int), "nosay_u": d["nosay"].where(d["union"] == 1)}
        self.group_sets = [(lab, np.where(self.hid & ((x[c] if c in x else d[c]) == v).to_numpy())[0]) for lab, c, v in GROUPS]

    def statistics(self, R, w):
        """R: dictionary of risk ranks with keys all, disclosed, random (list), and corrected versions.

        Keys that start with an underscore hold log odds and the corrections of random selections of cases.
        """
        out = {}
        hid, told, case = np.where(self.hid)[0], np.where(self.T)[0], self.iv
        share = np.bincount(self.g[case], w[case], self.G) / np.bincount(self.g, w, self.G)
        rand = np.mean(R["random"], axis=0) if len(R.get("random", [])) else None

        def put(name, m):
            out[name] = np.nanmean(m)
            for c, v in zip(self.countries, m):
                out[f"{name}|{c}"] = v

        def auc(m):                                      # the weighted mean rank of all women in a country is 50
            return (m - (50 - share * m) / (1 - share)) / 100 + 0.5

        def model(name, versions):
            put(f"rank never told, {name}", np.mean([self.mean(r, hid, w) for r in versions], axis=0))
            put(f"rank told, {name}", np.mean([self.mean(r, told, w) for r in versions], axis=0))
            put(f"auc, {name}", np.mean([auc(self.mean(r, case, w)) for r in versions], axis=0))
            for t in (10, 20):
                put(f"flagged {t}, never told, {name}", np.mean([self.mean((r >= 100 - t) * 100.0, hid, w) for r in versions], axis=0))
                put(f"flagged {t}, told, {name}", np.mean([self.mean((r >= 100 - t) * 100.0, told, w) for r in versions], axis=0))

        for name in R:
            v = R[name] if isinstance(R[name], (list, tuple)) else [R[name]]
            if len(v) and name[0] != "_":
                model(name, v)
        if rand is not None:
            diff = R["disclosed"] - rand
            h, t, b = self.contrast(diff, hid, told, w)
            put("H1", h)
            put("change told", t)
            put("H2", h - t)
            for n, v, u, a in zip(TERMS, b, self.slopes(diff, self.T, w), self.slopes(diff, self.hid, w, alone=True)):
                out[f"H3 {n}"], out[f"H3 told, {n}"], out[f"H3 alone, {n}"] = v, u, a
            told_100 = self.T * 100.0                    # telling someone as the outcome, in percentage points
            for n, v, a in zip(TERMS, self.slopes(told_100, self.V, w), self.slopes(told_100, self.V, w, alone=True)):
                out[f"tell {n}"], out[f"tell alone, {n}"] = v, a
            for lab, idx in self.group_sets:
                put(f"change, {lab}", self.mean(diff, idx, w))
                put(f"rank random, {lab}", self.mean(rand, idx, w))
            if "_odds" in R:                             # H3 without the upper limit of 100 that the risk rank has
                odds = R["_odds"]["disclosed"] - R["_odds"]["random"]
                put("log odds, never told", self.mean(odds, hid, w))
                put("log odds, told", self.mean(odds, told, w))
                for n, v in zip(TERMS, self.slopes(odds, self.hid, w)):
                    out[f"H3 log odds, {n}"] = v
            for q in (10, 20):                           # change in the share of women found when q% are flagged
                gap = (R["disclosed"] >= 100 - q) * 100.0 - np.mean([(r >= 100 - q) * 100.0 for r in R["random"]], axis=0)
                a, b = self.mean(gap, hid, w), self.mean(gap, told, w)
                put(f"change flagged {q}, never told", a)
                put(f"change flagged {q}, told", b)
                put(f"change flagged {q}, difference", a - b)
        for name in R:
            if name.startswith("corrected"):
                v = R[name] if isinstance(R[name], (list, tuple)) else [R[name]]
                put(f"H4, {name}", np.mean([self.mean(r - R["disclosed"], hid, w) for r in v], axis=0))
                for q in (10, 20):
                    put(f"gain flagged {q}, {name}", np.mean([self.mean(((r >= 100 - q) * 100.0 - (R["disclosed"] >= 100 - q) * 100.0), hid, w)
                                                              for r in v], axis=0))
                if "_" + name in R:                      # the same correction when telling is random
                    x = np.mean([self.mean(c - b, np.where(self.V & ~self.draw(k))[0], w) for k, b, c in R["_" + name]], axis=0)
                    put(f"gain random telling, {name}", x)
                    out[f"H4 above random telling, {name}"] = out[f"H4, {name}"] - out[f"gain random telling, {name}"]
                    for c in self.countries:
                        out[f"H4 above random telling, {name}|{c}"] = out[f"H4, {name}|{c}"] - out[f"gain random telling, {name}|{c}"]
        return out

    # ---- one full set of models
    def run(self, w=None, draws=range(C.DRAWS), splits=range(C.SPLITS), shares=(C.MAIN_SHARE,), versions=("approved",),
            boot=False, all_cases=True, null=()):
        """draws: random selections of cases. splits: random selections of surveyed women. null: random selections of
        cases on which the correction is repeated, which gives the gain when telling is random."""
        w = self.w if w is None else w
        R = {}
        use = ~self.hid if self.drop_hidden else None
        s = self.scores("disclosed", self.T.astype(float), w, use, boot)
        R["disclosed"] = self.ranks(s, w)
        if all_cases:
            R["all"] = self.ranks(self.scores("all", self.V.astype(float), w, None, boot), w)
        R["random"], total, base = [], 0.0, {}
        for r in list(draws) + [r for r in null if r not in draws]:
            y = self.draw(r)
            use = ~(self.V & ~y) if self.drop_hidden else None
            x = self.scores(("random", r), y.astype(float), w, use, boot)
            base[r] = self.ranks(x, w)
            if r in draws:
                R["random"].append(base[r])
                total = total + x
        if len(R["random"]):
            R["_odds"] = {"disclosed": s, "random": total / len(R["random"])}
        for v in versions:
            for sh in shares:
                name = f"corrected {v} {int(round(sh * 100))}"
                R[name] = [self.ranks(self.corrected(k, sh, w, v, boot), w) for k in splits]
                if len(null):
                    R["_" + name] = [(r, base[r], self.ranks(self.corrected(r, sh, w, v, boot, r), w)) for r in null]
        return R


def replicate(study, b, **kw):
    study.moved = {}
    w = study.boot_weights(np.random.default_rng([C.SEED, 11, b]))
    return study.statistics(study.run(w, boot=True, **kw), w)


def tuning():
    f = C.TAB / "tuning.json"
    return json.loads(f.read_text()) if f.exists() else {}
