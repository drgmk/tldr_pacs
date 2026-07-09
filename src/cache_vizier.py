"""Build ONE local cache of every VizieR-downloadable reference catalogue.

All the external reference catalogues the analysis compares against are public
VizieR tables, so they are cached together in a single reproducible DB,
``databases/external/vizier.sqlite`` (one table per catalogue / band), rebuilt
by this one script.  This replaces the older per-catalogue scripts
(``cache_mips24_vizier.py``, ``cache_hppsc_v2_vizier.py``) and the manual
``pasp119`` / ad-hoc ``hppsc_full`` dumps -- every table now has a recorded
VizieR provenance (``metadata`` table: catalog ID + queried_at).

Catalogues (``--only`` selects one; default builds all):

    hppsc_v1    VIII/106            Herschel/PACS Point Source Cat. (Marton+2017)
                                    -> HPPSC_070_v1 / _100_v1 / _160_v1
    hppsc_v2    J/A+A/688/A203      new HPPSC (Marton+2024)
                                    -> HPPSC_070_v2 / _100_v2 / _160_v2
    rieke       J/ApJ/620/1010      Rieke et al. (2005) MIPS-24 A-stars
                                    -> rieke05
    engelbracht J/PASP/119/994      Engelbracht et al. (2007) MIPS-24 calibrators
                                    -> engelbracht_table5 / engelbracht_table7
    gaspar      J/ApJ/768/25        Gáspár et al. (2013) DEBRIS/DUNES photometry
                                    -> gaspar_debris_dunes

The band/table names and column schemas are kept identical to the previous
per-catalogue DBs, so consumers only change which DB file they open:
``match_hppsc_to_psf.py``, ``match_hppsc_simbad.py``, ``match_hppsc_v2_to_psf.py``,
``match_gaspar_to_psf.py`` and ``mips24_calibration.ipynb``.

Run (network required):

    python src/cache_vizier.py               # rebuild every catalogue
    python src/cache_vizier.py --only rieke  # rebuild just one

Tycho-2 / Simbad are NOT here: those are per-field cone-search caches written
into the main DB for confusion flags (see ``cache_external_catalogs.py``), not
bulk reference tables.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sqlite3

import numpy as np


# --------------------------------------------------------------------------
# VizieR catalogue IDs
# --------------------------------------------------------------------------
HPPSC_V1_CATALOG = "VIII/106"
HPPSC_V2_CATALOG = "J/A+A/688/A203"
RIEKE_CATALOG = "J/ApJ/620/1010/table1"
ENGELBRACHT_CATALOG = "J/PASP/119/994"
GASPAR_CATALOG = "J/ApJ/768/25/table2"

RIEKE_FRACTIONAL_ERROR = 0.04   # Rieke table quotes no per-source errors

# VIII/106 sub-table -> (our band table, PACS wavelength um, Band code).
HPPSC_V1_TABLES = {
    "hppsc070": ("HPPSC_070_v1", 70, "blue"),
    "hppsc100": ("HPPSC_100_v1", 100, "green"),
    "hppsc160": ("HPPSC_160_v1", 160, "red"),
}

# J/A+A/688/A203 sub-table -> (our band table, wavelength um, flux column, Band).
HPPSC_V2_TABLES = {
    "bshrcds": ("HPPSC_070_v2", 70, "F70", "BS"),
    "blhrcds": ("HPPSC_100_v2", 100, "F100", "BL"),
    "rhrcds": ("HPPSC_160_v2", 160, "F160", "R"),
}

# Gáspár raw VizieR column -> our lower-case column (matches match_gaspar_to_psf).
GASPAR_COLS = {
    "S": "survey", "Name": "name", "SpT": "sptype", "Age": "age",
    "P24": "p24", "P70": "p70", "P100": "p100",
    "F24": "f24", "e_F24": "e_f24", "R24": "r24",
    "F70": "f70", "e_F70": "e_f70", "chi70": "chi70",
    "F100": "f100", "f_F100": "f_f100", "e_F100": "e_f100", "chi100": "chi100",
    "FIR?": "fir", "DD": "dd", "_RA": "ra", "_DE": "dec",
}
GASPAR_NUMERIC = ("p24", "p70", "p100", "f24", "e_f24", "r24", "f70", "e_f70",
                  "chi70", "f100", "e_f100", "chi100", "ra", "dec", "age")


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _value(row, name, cast=None):
    """Scalar from a masked astropy row, or None."""
    if name not in row.colnames:
        return None
    value = row[name]
    if np.ma.is_masked(value):
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, bytes):
        value = value.decode().strip()
    if isinstance(value, str):
        value = value.strip()
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return None
    return cast(value) if cast else value


def _flag(row, name):
    """VizieR '[ft]' flag -> 1/0/None (the old dumps stored these as INTEGER)."""
    v = _value(row, name, str)
    if v is None:
        return None
    v = v.strip().lower()
    if v in ("t", "true", "1"):
        return 1
    if v in ("f", "false", "0"):
        return 0
    return None


def _get_catalog(catalog):
    from astroquery.vizier import Vizier
    cats = Vizier(columns=["**"], row_limit=-1).get_catalogs(catalog)
    if len(cats) != 1:
        raise RuntimeError(f"Expected one VizieR table for {catalog}, got {len(cats)}")
    return cats[0]


def _drop(con, *tables):
    for t in tables:
        con.execute(f'DROP TABLE IF EXISTS "{t}"')


def _set_meta(con, catalog_label, catalog_id, queried_at, **extra):
    con.execute("CREATE TABLE IF NOT EXISTS metadata "
                "(key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    items = {f"{catalog_label}.catalog": catalog_id,
             f"{catalog_label}.queried_at": queried_at}
    items.update({f"{catalog_label}.{k}": v for k, v in extra.items()})
    con.executemany("INSERT OR REPLACE INTO metadata VALUES (?,?)",
                    [(k, str(v)) for k, v in items.items()])


# --------------------------------------------------------------------------
# per-catalogue builders (each writes into the shared connection)
# --------------------------------------------------------------------------
HPPSC_V1_SCHEMA = """
CREATE TABLE "{table}" (
    name TEXT, band TEXT, ra REAL, dec_ REAL, raerr REAL, decerr REAL,
    flux REAL, snr REAL, snrnoise REAL, stn REAL, rms REAL, strn REAL,
    fratio REAL, fwhmxfit REAL, fwhmyfit REAL, flag_elong REAL,
    edgeflag INTEGER, flag_blend INTEGER, warmat INTEGER, obsid INTEGER,
    ssomapflag INTEGER
)
"""


def build_hppsc_v1(con):
    """VIII/106 point-source catalogue -> HPPSC_0x0_v1 (bulk-dump schema)."""
    queried_at = datetime.now(timezone.utc).isoformat()
    totals = {}
    for subtable, (table, wav, band) in HPPSC_V1_TABLES.items():
        vt = _get_catalog(f"{HPPSC_V1_CATALOG}/{subtable}")
        _drop(con, table)
        con.execute(HPPSC_V1_SCHEMA.format(table=table))
        rows = []
        for r in vt:
            rows.append((
                _value(r, "Name", str), band,
                _value(r, "RAJ2000", float), _value(r, "DEJ2000", float),
                _value(r, "e_RAJ2000", float), _value(r, "e_DEJ2000", float),
                _value(r, "Flux", float), _value(r, "snr", float),
                _value(r, "snrnoise", float), _value(r, "stn", float),
                _value(r, "rms", float), _value(r, "strn", float),
                _value(r, "Fratio", float), _value(r, "FWHMXfit", float),
                _value(r, "FWHMYfit", float), _value(r, "Elong", float),
                _flag(r, "Edge"), _value(r, "Blend", int), _flag(r, "Warmat"),
                _value(r, "ObsId", int), _flag(r, "SSOmap"),
            ))
        con.executemany(f'INSERT INTO "{table}" VALUES ({",".join("?" * 21)})', rows)
        con.execute(f'CREATE INDEX "idx_{table}_obsid" ON "{table}" (obsid)')
        totals[table] = len(rows)
        print(f"  {subtable} -> {table}: {len(rows)} rows", flush=True)
    _set_meta(con, "hppsc_v1", HPPSC_V1_CATALOG, queried_at,
              **{f"rows_{t}": n for t, n in totals.items()})
    con.commit()
    print(f"hppsc_v1: {sum(totals.values())} rows")


HPPSC_V2_SCHEMA = """
CREATE TABLE "{table}" (
    name TEXT, band TEXT, ra REAL, dec_ REAL, raerr REAL, decerr REAL,
    flux_mJy REAL, e_flux_mJy REAL, snr REAL, strn REAL,
    fwhmx REAL, fwhmy REAL, obsid INTEGER, level TEXT, mode TEXT
)
"""


def _v2_designation(ra_deg, dec_deg):
    """IAU-style 'HPPSC2 J...' name from decimal degrees (unique per source)."""
    if ra_deg is None or dec_deg is None:
        return None
    ra_h = ra_deg / 15.0
    hh = int(ra_h)
    mm = int((ra_h - hh) * 60)
    ss = (ra_h - hh - mm / 60.0) * 3600.0
    sign = "+" if dec_deg >= 0 else "-"
    d = abs(dec_deg)
    dd = int(d)
    dm = int((d - dd) * 60)
    ds = (d - dd - dm / 60.0) * 3600.0
    return (f"HPPSC2 J{hh:02d}{mm:02d}{ss:05.2f}"
            f"{sign}{dd:02d}{dm:02d}{ds:04.1f}")


def build_hppsc_v2(con):
    """J/A+A/688/A203 high-reliability bands -> HPPSC_0x0_v2."""
    queried_at = datetime.now(timezone.utc).isoformat()
    totals = {}
    for subtable, (table, wav, fcol, band) in HPPSC_V2_TABLES.items():
        vt = _get_catalog(f"{HPPSC_V2_CATALOG}/{subtable}")
        _drop(con, table)
        con.execute(HPPSC_V2_SCHEMA.format(table=table))
        rows = []
        for r in vt:
            ra = _value(r, "RAJ2000", float)
            dec = _value(r, "DEJ2000", float)
            rows.append((
                _v2_designation(ra, dec), band, ra, dec,
                _value(r, "e_RAJ2000", float), _value(r, "e_DEJ2000", float),
                _value(r, fcol, float), _value(r, "e_" + fcol, float),
                _value(r, "S/N", float), _value(r, "strn", float),
                _value(r, "FWHMX", float), _value(r, "FWHMY", float),
                _value(r, "ObsId", int), _value(r, "Level", str),
                _value(r, "Mode", str),
            ))
        con.executemany(f'INSERT INTO "{table}" VALUES ({",".join("?" * 15)})', rows)
        con.execute(f'CREATE INDEX "idx_{table}_obsid" ON "{table}" (obsid)')
        totals[table] = len(rows)
        print(f"  {subtable} -> {table}: {len(rows)} rows", flush=True)
    _set_meta(con, "hppsc_v2", HPPSC_V2_CATALOG, queried_at,
              **{f"rows_{t}": n for t, n in totals.items()})
    con.commit()
    print(f"hppsc_v2: {sum(totals.values())} rows")


def build_rieke(con):
    """J/ApJ/620/1010 Rieke et al. (2005) -> rieke05."""
    queried_at = datetime.now(timezone.utc).isoformat()
    vt = _get_catalog(RIEKE_CATALOG)
    _drop(con, "rieke05")
    con.execute("""CREATE TABLE rieke05 (
        recno INTEGER PRIMARY KEY, name TEXT, simbad_name TEXT,
        ra REAL, dec REAL, f24_mjy REAL, e_f24_mjy REAL,
        excess_ratio REAL, sp_type TEXT, flux_reference TEXT,
        queried_at TEXT NOT NULL)""")
    rows = []
    for r in vt:
        flux_jy = _value(r, "F24um", float)
        f_mjy = flux_jy * 1000 if flux_jy is not None else None
        rows.append((
            _value(r, "recno", int), _value(r, "Name", str),
            _value(r, "SimbadName", str), _value(r, "_RA", float),
            _value(r, "_DE", float), f_mjy,
            f_mjy * RIEKE_FRACTIONAL_ERROR if f_mjy is not None else None,
            _value(r, "Ratio", float), _value(r, "SpType", str),
            _value(r, "r_F24um", str), queried_at,
        ))
    con.executemany("INSERT INTO rieke05 VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows)
    _set_meta(con, "rieke", RIEKE_CATALOG, queried_at,
              fractional_error_assumed=RIEKE_FRACTIONAL_ERROR, rows=len(rows))
    con.commit()
    print(f"rieke: {len(rows)} rows -> rieke05")


def build_engelbracht(con):
    """J/PASP/119/994 (Engelbracht+2007): calibrators (table5) + rejects (table7)."""
    queried_at = datetime.now(timezone.utc).isoformat()
    n = {}
    for subtable, out in (("table5", "engelbracht_table5"),
                          ("table7", "engelbracht_table7")):
        df = _get_catalog(f"{ENGELBRACHT_CATALOG}/{subtable}").to_pandas()
        df.to_sql(out, con, if_exists="replace", index=False)
        n[out] = len(df)
        print(f"  {subtable} -> {out}: {len(df)} rows", flush=True)
    _set_meta(con, "engelbracht", ENGELBRACHT_CATALOG, queried_at,
              **{f"rows_{t}": v for t, v in n.items()})
    con.commit()
    print(f"engelbracht: {sum(n.values())} rows")


def build_gaspar(con):
    """J/ApJ/768/25 table2 (Gáspár+2013 DEBRIS/DUNES) -> gaspar_debris_dunes."""
    queried_at = datetime.now(timezone.utc).isoformat()
    import pandas as pd
    df = _get_catalog(GASPAR_CATALOG).to_pandas()
    df = df[list(GASPAR_COLS)].rename(columns=GASPAR_COLS)
    for c in GASPAR_NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.to_sql("gaspar_debris_dunes", con, if_exists="replace", index=False)
    _set_meta(con, "gaspar", GASPAR_CATALOG, queried_at, rows=len(df))
    con.commit()
    print(f"gaspar: {len(df)} rows -> gaspar_debris_dunes")


BUILDERS = {
    "hppsc_v1": build_hppsc_v1,
    "hppsc_v2": build_hppsc_v2,
    "rieke": build_rieke,
    "engelbracht": build_engelbracht,
    "gaspar": build_gaspar,
}


def main():
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path,
                    default=root / "databases" / "external" / "vizier.sqlite",
                    help="merged VizieR cache DB (default: databases/external/vizier.sqlite)")
    ap.add_argument("--only", choices=sorted(BUILDERS),
                    help="rebuild just one catalogue (default: all)")
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    todo = [args.only] if args.only else list(BUILDERS)
    with sqlite3.connect(args.out) as con:
        for name in todo:
            print(f"== {name} ==", flush=True)
            BUILDERS[name](con)
    print(f"\nDone -> {args.out}")


if __name__ == "__main__":
    main()
