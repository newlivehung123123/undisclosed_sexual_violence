"""Step 1. Read the women's file (Individual Recode, SPSS) of every survey.

Each zip file is opened from data_raw. Only the columns in config.KEEP are read,
and only women who were selected and interviewed for the violence module are kept.
The large SPSS file is unpacked to a temporary folder that is removed afterwards.
"""
import sys, zipfile, tempfile, shutil, json
from pathlib import Path
import pandas as pd, pyreadstat
from joblib import Parallel, delayed
import config as C


def find(stem):
    """Return the zip or sav file of a survey, whatever the case of the name."""
    hits = [p for p in C.RAW.rglob("*") if p.is_file() and p.name.upper().startswith(stem)
            and p.suffix.upper() in (".ZIP", ".SAV")]
    hits.sort(key=lambda p: (p.suffix.upper() != ".SAV", len(p.name)))
    return hits[0] if hits else None


def read_survey(stem):
    src = find(stem)
    if src is None:
        return stem, None, "file not found"
    tmp = Path(tempfile.mkdtemp(prefix=f"{stem}_", dir=C.DATA))
    try:
        if src.suffix.upper() == ".ZIP":
            with zipfile.ZipFile(src) as z:
                name = [n for n in z.namelist() if n.upper().endswith(".SAV")]
                if len(name) != 1:
                    return stem, None, f"{len(name)} SPSS files in the zip"
                sav = tmp / "survey.sav"                       # fixed name, no path from the archive is used
                with z.open(name[0]) as a, open(sav, "wb") as b:
                    shutil.copyfileobj(a, b, 1 << 24)
        else:
            sav = src
        _, meta = pyreadstat.read_sav(str(sav), metadataonly=True)
        cols = {c.upper(): c for c in meta.column_names}
        want = [cols[k] for k in C.KEEP if k in cols]
        parts, n_all, unit = [], 0, "V021"
        seen = {k: set() for k in ("V021", "V022", "V023", "V024 and V025")}   # sampling variables of all women, for the comparison with the report
        for df, _ in pyreadstat.read_file_in_chunks(pyreadstat.read_sav, str(sav), chunksize=200_000, usecols=want):
            df.columns = [c.upper() for c in df.columns]
            if "V021" not in df or df["V021"].isna().all():         # India 2005–06 gives the primary sampling unit only in V001
                df["V021"], unit = df["V001"], "V001"
            n_all += len(df)
            for k in seen:
                if k in df:
                    seen[k].update(df[k].dropna().unique())
            seen["V024 and V025"].update((df["V024"] * 10 + df["V025"]).dropna().unique())
            parts.append(df[df["V044"] == 1])
        d = pd.concat(parts, ignore_index=True)
        d.insert(0, "FILE", stem)
        labels = {k: meta.column_names_to_labels.get(cols[k]) for k in C.KEEP if k in cols}
        values = {k: {str(a): b for a, b in meta.variable_value_labels.get(cols[k], {}).items()} for k in C.KEEP if k in cols}
        (C.DATA / "extract").mkdir(exist_ok=True)
        d.to_parquet(C.DATA / "extract" / f"{stem}.parquet")
        (C.DATA / "extract" / f"{stem}_labels.json").write_text(json.dumps(
            dict(all_women=n_all, module_women=len(d), unit_variable=unit, sampling={k: len(v) for k, v in seen.items()},
                 missing_columns=[k for k in C.KEEP if k not in cols],
                 labels=labels, values=values), ensure_ascii=False, indent=1))
        return stem, len(d), f"{n_all} women in the file"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    C.DATA.mkdir(parents=True, exist_ok=True)
    todo = sys.argv[1:] or [s[0] for s in C.SURVEYS]
    big = [s for s in todo if s in ("IAIR74", "IAIR7E")]        # one at a time to limit disk and memory use
    res = Parallel(n_jobs=4)(delayed(read_survey)(s) for s in todo if s not in big)
    res += [read_survey(s) for s in big]
    for r in res:
        print(*r)
