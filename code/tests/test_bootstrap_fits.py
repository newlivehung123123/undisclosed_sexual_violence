"""The fast refits in the bootstrap must give the same statistics as complete refits. Uses the simulated women."""
import sys, zlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import engine as E, numpy as np, pandas as pd

d = E.women()
d = d[~d.file.str.startswith("IA") | (d.psu.map(lambda s: zlib.crc32(s.encode())) % 5 == 0)]        # a fifth of the Indian sampling units
kw = dict(draws=range(2), splits=range(1), null=range(1))
st = E.Study(d, **E.tuning())
base = pd.Series(st.statistics(st.run(**kw), st.w))
fast = pd.Series(E.replicate(st, 0, **kw))
w = st.boot_weights(np.random.default_rng([E.C.SEED, 11, 0]))
new = E.Study(d, **E.tuning())
new.borrow = False
full = pd.Series(new.statistics(new.run(w, **kw), w))
keep = ["H1", "H2", "H3 union", "H3 nocash", "H3 nosay", "H4, corrected approved 40", "H4 above random telling, corrected approved 40", "auc, disclosed", "flagged 10, never told, disclosed"]
print(pd.DataFrame({"full sample": base, "fast": fast, "complete": full, "difference": fast - full}).loc[keep].round(4))
gap = float((fast - full)[[n for n in fast.index if "|" not in n and "rank" in n]].abs().max())
print("largest difference in an average risk rank", round(gap, 4))
assert gap < 0.05
