"""Check the coding rules of step 2 on a few hand-made women. Usage: python3 tests/test_coding.py

The survey is invented and holds no DHS data. The test runs in a temporary folder.
"""
import json, os, sys, tempfile
from pathlib import Path

os.environ["DHS_ROOT"] = tempfile.mkdtemp()
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import config as C
import step2_code as S2

LABELS = {"D105H": "Ever been physically forced into unwanted sex by husband/partner",
          "D105I": "Ever been forced into other unwanted sexual acts by husband/partner",
          "D105K": "Ever been physically forced to perform sexual acts respondent didn't want to",
          "D105L": "Ever tried or attempted to force sexual intercourse",
          "D119A": "Source of help: own family", "D119B": "Source of help: fought back", "D119XE": "Source of help: police",
          "D119Y": "Source of help: no one", "S1133A": "Fought back physically", "S1133B": "Fought back verbally"}
BASE = dict(V012=30, V013=4, V021=1, V022=1, V023=1, V024=1, V025=1, D005=1_000_000, V005=1_000_000, V044=1, V106=1, V133=5, V155=2, V190=3,
            V201=2, V213=0, V501=1, V502=1, V511=20, V714=1, V731=1, V741=1, V743A=1, V743B=2, V743D=4, V744A=0, V744B=0, V744C=1, V744D=0,
            V744E=0, V157=0, V158=2, V159=3, V467B=1, V467C=2, V467D=0, V467F=1, V730=35, V701=1, V705=2, D113=1, D114=1, D121=0,
            D101A=0, D101B=1, D101C=1, D101D=1, D101E=0, D108=0, D105A=0, D105B=0, D105C=0, D105D=0, D105E=0, D105F=0, D105G=0,
            D105H=0, D105I=0, D105K=0, D105L=0, D124=0, D125=0, D115Y=1, D118Y=1,
            D119A=np.nan, D119B=np.nan, D119XE=np.nan, D119Y=np.nan, D128=np.nan, S1133A=np.nan, S1133B=np.nan, D123=np.nan)
HELP0 = dict(D119A=0, D119B=0, D119XE=0, D119Y=1)
WOMEN = {                       # what is changed from BASE, and what the coded row must hold
    "no violence": ({}, dict(sv=0, pv=0)),
    "forced sex, told no one": (dict(D105H=1, D128=0, **HELP0), dict(sv=1, sv_partner=1, sv_partner_common=1, told=0, told_formal=0, sv_only=1)),
    "ever but not in the past year": (dict(D105H=3, D128=0, **HELP0), dict(sv=1, told=0)),
    "third act only": (dict(D105K=2, D128=0, **HELP0), dict(sv=1, sv_partner=1, sv_partner_common=0)),
    "attempt only": (dict(D105L=1), dict(sv=0, sv_partner=0, pv=0)),
    "by someone else": (dict(D124=1, D128=1, **HELP0), dict(sv=1, sv_partner=0, told=1, told_formal=0)),
    "asked family for help": (dict(D105H=1, D105A=1, **{**HELP0, "D119A": 1, "D119Y": 0}), dict(sv=1, pv=1, sv_only=0, told=1, told_formal=0)),
    "went to the police": (dict(D105I=1, **{**HELP0, "D119XE": 1, "D119Y": 0}), dict(sv=1, told=1, told_formal=1)),
    "fought back only": (dict(D105H=1, D128=0, **{**HELP0, "D119B": 1, "D119Y": 0}), dict(sv=1, told=0, told_formal=0)),
    "sought help, source not in the file": (dict(D105H=1, **{**HELP0, "D119Y": 0}), dict(sv=1, told=1, sought_help=1, told_formal=0)),
    "fought back in a question of its own": (dict(D105H=1, S1133A=1, S1133B=0, **{**HELP0, "D119Y": 0}), dict(sv=1, told=np.nan, sought_help=0, help_or_fought=1)),
    "forced first intercourse only": (dict(D123=2), dict(sv=0, first_forced=1)),
    "refused the question on sexual acts": (dict(D125=3), dict(sv=0)),
    "no say": (dict(V743A=4, V743B=5, V743D=4), dict(nosay=1, p_say="none")),
    "say in two decisions": ({}, dict(nosay=0, p_say="two")),
    "works without cash": (dict(V741=0), dict(nocash=1, p_work="works, no cash")),
    "works for cash": ({}, dict(nocash=0, p_work="works for cash")),
    "not working": (dict(V714=0, V731=0, V741=np.nan), dict(nocash=1, p_work="not working")),
    "worked for cash earlier in the year": (dict(V714=0, V731=1, V741=1), dict(nocash=0, cash_12m=1, p_work="not working")),
    "no question on sexual violence answered": (dict(D105H=np.nan, D105I=np.nan, D105K=np.nan, D124=np.nan, D125=np.nan), dict(sv=np.nan)),
    "never married, asked about other people only": (dict(V501=0, V502=0, D105H=np.nan, D105I=np.nan, D105K=np.nan), dict(sv=0, sv_partner=0, never=1)),
    "separated": (dict(V501=5, V502=2, V743A=np.nan, V743B=np.nan, V743D=np.nan), dict(union=0, nosay=0, widowed=0, never=0)),
    "widowed": (dict(V501=3, V502=2, V743A=np.nan, V743B=np.nan, V743D=np.nan), dict(union=0, widowed=1)),
}

if __name__ == "__main__":
    d = pd.DataFrame([{**BASE, **change} for change, _ in WOMEN.values()])
    d["V021"] = np.arange(len(d)) + 1
    d["V022"] = np.arange(len(d)) % 2 + 1
    (C.DATA / "extract").mkdir(parents=True)
    d.to_parquet(C.DATA / "extract" / "TEST.parquet")
    (C.DATA / "extract" / "TEST_labels.json").write_text(json.dumps({"labels": {**{k: k for k in d}, **LABELS}, "values": {}}))
    o, log, _ = S2.code_survey("TEST", "Test", "TST", "2020")
    wrong = 0
    for (name, (_, want)), (_, got) in zip(WOMEN.items(), o.iterrows()):
        for k, v in want.items():
            if got[k] != v and not (pd.isna(v) and pd.isna(got[k])):
                wrong += 1
                print(f"WRONG  {name}: {k} is {got[k]!r} and should be {v!r}")
    print(f"{sum(len(w[1]) for w in WOMEN.values())} checks on {len(WOMEN)} women, {wrong} wrong")
    sys.exit(wrong > 0)
