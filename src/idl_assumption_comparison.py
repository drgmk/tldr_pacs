"""Does the Python↔IDL flux offset (~2-3% low, per `idl_comparison.ipynb`) come
from the background subtraction or from the PSF model?

Repeats the `idl_comparison.ipynb` flux statistic, but for three Python variants
against the same `psffitting_IDL`, all in databases/validation/herscheldb_idltest.sqlite:

  - psffitting_python       : clean PSF + clipped-median background (science baseline)
  - psffitting_python_nobg  : clean PSF + NO background   (this run: --background none)
  - psffitting_python_idl   : idl   PSF model              (already in the DB)

If the offset is background-driven, the *_nobg ratio moves toward 1.0; if it is
PSF-model-driven, the *_idl ratio does. Focus sample, primaries only, S/N >= cut.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DB = HERE.parent / "databases" / "validation" / "herscheldb_idltest.sqlite"
FOCUS_FLAGS = (1, 3)
WAVES = (70, 100, 160)
SNR_GOOD = 10.0

VARIANTS = {
    "clean+bg (baseline)": "psffitting_python",
    "clean+nobg":          "psffitting_python_nobg",
    "idl-PSF":             "psffitting_python_idl",
}


def nmad(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return np.nan if not len(x) else 1.4826 * np.nanmedian(np.abs(x - np.nanmedian(x)))


def load(con, table):
    q = f"""
        SELECT p.ObsId, p.name, p.wav,
               p.flux_uncorrected AS py_psf, i.flux_uncorrected AS idl_psf,
               p.apflux_corrected AS py_ap,  i.apflux_corrected AS idl_ap,
               p.e_flux AS py_e, c.classification_flag
        FROM "{table}" p
        JOIN psffitting_IDL i
          ON p.ObsId=i.ObsId AND p.name=i.name AND p.wav=i.wav
        LEFT JOIN psf_source_classification c
          ON p.ObsId=c.obsid AND p.name=c.name
    """
    df = pd.read_sql_query(q, con)
    df = df[~df.name.str.match(r".+X\d+$")].copy()           # primaries only
    df["wav_i"] = df.wav.round().astype(int)
    df["focus"] = df.classification_flag.isin(FOCUS_FLAGS)
    df["snr"] = df.py_psf.abs() / df.py_e
    df["psf_ratio"] = df.py_psf / df.idl_psf
    df["ap_ratio"] = df.py_ap / df.idl_ap
    return df


def stats(df, ratiocol, idlcol, pycol, snr_min=SNR_GOOD):
    sub = df[df.focus & (df.snr >= snr_min)]
    out = {}
    for wav in WAVES:
        g = sub[(sub.wav_i == wav) & (sub[idlcol] > 0) & (sub[pycol] > 0)]
        rv = g[ratiocol].to_numpy(float)
        rv = rv[np.isfinite(rv)]
        out[wav] = (np.median(rv), nmad(rv), len(rv)) if len(rv) else (np.nan, np.nan, 0)
    return out


def main():
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    have = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    print(f"DB: {DB.name}\nfocus sample (classes {FOCUS_FLAGS}), primaries, S/N >= {SNR_GOOD:g}\n")
    for measure, ratiocol, idlcol, pycol in [
        ("PSF flux  (Python / IDL)", "psf_ratio", "idl_psf", "py_psf"),
        ("Aperture  (Python / IDL)", "ap_ratio", "idl_ap", "py_ap"),
    ]:
        print(f"=== {measure} ===")
        print(f"{'variant':22s} " + "  ".join(f"{w}um (med / nmad / n)".rjust(22) for w in WAVES))
        for label, table in VARIANTS.items():
            if table not in have:
                print(f"{label:22s} (table {table} missing)")
                continue
            s = stats(load(con, table), ratiocol, idlcol, pycol)
            cells = []
            for w in WAVES:
                med, nm, n = s[w]
                cells.append(f"{med:6.3f} / {nm:5.3f} / {n:4d}".rjust(22))
            print(f"{label:22s} " + "  ".join(cells))
        print()


if __name__ == "__main__":
    main()
