"""Statistical power of the six hypothesis tests, calculated with the models of the paper on simulated women.

Every simulated data set has the sample sizes, prevalence and differences between groups of women in the DHS tables
(tests/make_simulated_files.py). The Python code that codes the surveys, fits the models and calculates the tests is the
code used for the real data. No answer of a real woman is used.

The standard error of every test is the bootstrap standard error, as in the paper. A few bootstrap samples are drawn in
every simulated data set, and the variances are averaged over the data sets.

python3 power.py run SCENARIO FIRST LAST FOLDER   two files per simulated data set (scenario published, half or null)
python3 power.py table FOLDER                     power of every test, output/power/power.csv
"""
import json, os, shutil, sys, tempfile, time
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm
import config as C, engine as E, inference as I, step2_code as S2
sys.path.insert(0, str(Path(__file__).parent / "tests"))
import make_simulated_files as M

SCALE = float(os.environ.get("DHS_SCALE", 1))
BOOT = int(os.environ.get("DHS_BOOT", 4))                   # bootstrap samples in every simulated data set
PENALTY = Path(__file__).parent / "power_penalty.json"      # chosen by step3_tune.py on one simulated data set


def data(scen, rep, folder):
    """Simulate the 18 surveys and code them with step2_code.py."""
    tmp = Path(tempfile.mkdtemp(prefix=f"{scen}{rep}_", dir=folder))
    C.DATA = tmp
    try:
        (tmp / "extract").mkdir()
        out = []
        for j, (stem, _, country, iso, years) in enumerate(C.SURVEYS):
            d, lab = M.survey(j, stem, country, None, SCALE, scen, rep + 1)
            d[[c for c in C.KEEP if c in d]].to_parquet(tmp / "extract" / f"{stem}.parquet")
            (tmp / "extract" / f"{stem}_labels.json").write_text(json.dumps(dict(all_women=len(d), module_women=len(d), labels=lab, values={})))
            out.append(S2.code_survey(stem, country, iso, years)[0])
        w = pd.concat(out, ignore_index=True)
        return w[(w["dweight"] > 0) & w["sv"].notna() & ~((w["sv"] == 1) & w["told"].isna())].reset_index(drop=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


STATS = {k: v[0] for k, v in I.HYPOTHESES.items()}
SIGN = {k: v[1] for k, v in I.HYPOTHESES.items()}
KEPT = [*STATS.values(), "H4, corrected approved 40"]


def shares_told(st):
    """Percent of women with sexual violence who told someone, in every survey."""
    x = pd.Series(st.T[st.iv].astype(float)).groupby(st.f[st.iv]).mean()
    return {f"told, {st.files[i]}": 100 * m for i, m in x.items()}


def one(scen, rep, folder):
    f = folder / f"{scen}_{rep:03d}.csv"
    if f.exists():
        return
    save = lambda x, f: (x.to_csv(f.with_suffix(".part")), f.with_suffix(".part").replace(f))
    t = time.time()
    st = E.Study(data(scen, rep, folder), **json.loads(PENALTY.read_text()))
    st.d = None
    x = st.statistics(st.run(draws=range(40), splits=range(10), null=range(10)), st.w)
    x |= shares_told(st)
    x |= {"cases": int(st.V.sum()), "told": int(st.T.sum())}
    few = dict(draws=range(10), splits=range(5), null=range(5))        # the settings of the bootstrap in the paper
    base = pd.Series(st.statistics(st.run(**few), st.w))
    reps = pd.DataFrame([E.replicate(st, b, **few) for b in range(BOOT)]) - base
    save(reps[KEPT].rename_axis("sample"), folder / "boot" / f.name)
    x["seconds"] = round(time.time() - t)
    save(pd.Series(x).rename_axis("statistic").rename("value"), f)
    print(scen, rep, x["seconds"], "s", flush=True)


def table(folder):
    x = {}
    for f in sorted(folder.glob("*_[0-9][0-9][0-9].csv")):
        scen, rep = f.stem.split("_")
        x[scen, int(rep)] = pd.read_csv(f, index_col=0)["value"]
    x = pd.DataFrame(x).T
    boot = {(i[0], i[1], b): r for i in x.index for b, r in pd.read_csv(folder / "boot" / f"{i[0]}_{i[1]:03d}.csv", index_col=0).iterrows()}
    boot = pd.DataFrame(boot).T
    sets = {"paper": STATS, "H4 against zero": STATS | {"H4": "H4, corrected approved 40"}}
    rows = []
    for lab, stats in sets.items():
        for scen, g in x.groupby(level=0):
            r = boot.loc[scen]
            se = np.sqrt(r.groupby(level=0).var(ddof=1).mean())        # bootstrap standard error, averaged over data sets
            z = pd.DataFrame({h: g[s] / se[s] for h, s in stats.items()})
            p = pd.DataFrame(2 * norm.sf(z.abs()), z.index, z.columns)
            ph = p.apply(lambda r: pd.Series(I.holm(r), r.index), axis=1)
            for h, s in stats.items():
                ok = np.sign(z[h]) == SIGN[h]
                rows.append(dict(tests=lab, scenario=scen, hypothesis=h, data_sets=len(g), samples=len(r), mean=g[s].mean(), se=se[s], sd_between=g[s].std(),
                                 power_unadjusted=100 * ((p[h] < .05) & ok).mean(), power_holm=100 * ((ph[h] < .05) & ok).mean(),
                                 either_sign=100 * (p[h] < .05).mean(), either_sign_holm=100 * (ph[h] < .05).mean(), any_holm=100 * (ph < .05).any(axis=1).mean(),
                                 power_normal=100 * norm.cdf(SIGN[h] * g[s].mean() / se[s] - norm.isf(.025)),
                                 detectable=se[s] * (norm.isf(.05 / 12) + norm.isf(.2))))
    pd.DataFrame(rows).to_csv(folder / "power.csv", index=False)
    x.groupby(level=0).mean().T.to_csv(folder / "means.csv")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        folder = Path(sys.argv[5])
        (folder / "boot").mkdir(parents=True, exist_ok=True)
        Parallel(n_jobs=I.JOBS)(delayed(one)(sys.argv[2], r, folder) for r in range(int(sys.argv[3]), int(sys.argv[4])))
    else:
        table(Path(sys.argv[2]))
