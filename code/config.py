"""Settings shared by every script.

The folder of DHS files can be changed with the environment variable DHS_ROOT,
which the test on simulated women uses.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # the scripts run several processes at once
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("DHS_ROOT", HERE))
RAW, DATA, OUT = ROOT / "data_raw", ROOT / "data", ROOT / "output"
TAB, FIG = OUT / "tables", OUT / "figures"

SEED = 20261223
FOLDS = 5
DRAWS = 100            # random selections of cases for the random-cases model
BOOT = 1000            # bootstrap samples of primary sampling units
SHARES = (0.10, 0.20, 0.40)   # shares of women surveyed for the corrected model
MAIN_SHARE = 0.40
SPLITS = 10            # random choices of the surveyed women, averaged

# file stem, survey id in the DHS API, country, ISO3, label of the survey years
SURVEYS = [
    ("AFIR71", "AF2015DHS", "Afghanistan", "AFG", "2015"),
    ("KHIR73", "KH2014DHS", "Cambodia", "KHM", "2014"),
    ("KHIR82", "KH2021DHS", "Cambodia", "KHM", "2021–22"),
    ("IAIR52", "IA2006DHS", "India", "IND", "2005–06"),
    ("IAIR74", "IA2015DHS", "India", "IND", "2015–16"),
    ("IAIR7E", "IA2020DHS", "India", "IND", "2019–21"),
    ("MMIR71", "MM2016DHS", "Myanmar", "MMR", "2015–16"),
    ("NPIR61", "NP2011DHS", "Nepal", "NPL", "2011"),
    ("NPIR7H", "NP2016DHS", "Nepal", "NPL", "2016"),
    ("NPIR82", "NP2022DHS", "Nepal", "NPL", "2022"),
    ("PKIR71", "PK2017DHS", "Pakistan", "PAK", "2017–18"),
    ("PGIR71", "PG2017DHS", "Papua New Guinea", "PNG", "2016–18"),
    ("PHIR52", "PH2008DHS", "Philippines", "PHL", "2008"),
    ("PHIR61", "PH2013DHS", "Philippines", "PHL", "2013"),
    ("PHIR71", "PH2017DHS", "Philippines", "PHL", "2017"),
    ("PHIR82", "PH2022DHS", "Philippines", "PHL", "2022"),
    ("TLIR61", "TL2009DHS", "Timor-Leste", "TLS", "2009–10"),
    ("TLIR71", "TL2016DHS", "Timor-Leste", "TLS", "2016"),
]
COUNTRIES = sorted({s[2] for s in SURVEYS})
LATEST = {}
for _s in SURVEYS:
    LATEST[_s[2]] = _s[0]      # surveys are listed in date order within a country

_L = "ABCDEFGHIJKLMNOPQRSTUVWX"
D119 = [f"D119{c}" for c in _L] + ["D119Y"] + [f"D119X{c}" for c in "ABCDEFGHIJK"]
D115 = [f"D115{c}" for c in _L[1:]] + ["D115Y"] + [f"D115X{c}" for c in "ABCDEFGHIJK"]
D118 = [f"D118{c}" for c in _L] + ["D118Y"] + [f"D118X{c}" for c in "ABCDEFGHIJK"]
FOUGHT_BACK = ["S1133A", "S1133B"]
FORMAL = ["D119XB", "D119XE", "D119XG", "D119XH"]   # social service, police, lawyer, doctor

KEEP = (
    "CASEID V000 V001 V002 V003 V005 V007 V012 V013 V021 V022 V023 V024 V025 V044 "
    "V106 V107 V133 V149 V155 V130 V131 V151 V153 V157 V158 V159 V169A V170 V171A V171B "
    "V190 V191 V201 V213 V218 V467A V467B V467C V467D V467E V467F V481 V501 V502 V505 "
    "V511 V512 V525 V531 V701 V702 V704 V705 V714 V716 V717 V730 V731 V732 V739 V741 "
    "V743A V743B V743C V743D V743E V743F V744A V744B V744C V744D V744E V745A V745B V746 "
    "D005 D101A D101B D101C D101D D101E D101F D102 D103A D103B D103C D104 "
    "D105A D105B D105C D105D D105E D105F D105G D105H D105I D105J D105K D105L D105M D105N D106 D107 D108 "
    "D109 D110A D110B D110D D111 D112 D113 D114 D116 D117A D120 D121 "
    "D122A D122B D122C D123 D124 D125 D126 D127 D128 D129 D130A D130B "
    "S1133A S1133B"          # Philippines 2008: fought back physically, fought back verbally
).split() + D115 + D118 + D119
